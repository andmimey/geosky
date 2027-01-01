"""The shapes of dry land: a stony plain cut by dry washes, and a sand sea. Pure numpy.

Both are worked out at every point of the mesh from formulas, not on a grid beforehand, so a crest of sand or the bank of a wash is as sharp
as the mesh is fine. Lines that run over the land (crests, washes) are where a slowly wandering count of lengths passes a whole
number, which keeps them apart, lets them wander, and lets them move smoothly when a parameter changes.
"""

from __future__ import annotations

import numpy as np

from .terrain_noise import fbm2, noise2
from .terrain_shape import smoothstep


def _axes(x, y, bearing: float) -> tuple[np.ndarray, np.ndarray]:
    """Meters along a compass bearing and to the right of it."""
    az = np.radians(bearing)
    return x * np.sin(az) + y * np.cos(az), x * np.cos(az) - y * np.sin(az)


def _higher(a, b, soft: float) -> np.ndarray:
    """The higher of two surfaces, with the crease between them rounded over about ``soft`` meters of height."""
    return 0.5 * (a + b + np.sqrt((a - b) ** 2 + soft * soft)) - 0.5 * soft


# ---------------------------------------------------------------------------------- the stony plain

#: Washes of three sizes: distance apart as a share of feature_size, width and depth against the main ones, how far they wander,
#: and how much of them there is (the small ones begin somewhere on the ground between the large).
WASHES = ((1.0, 1.0, 1.0, 0.42, 1.0), (0.83, 0.62, 0.70, 0.55, 0.5), (0.34, 0.30, 0.42, 0.50, 0.62), (0.105, 0.13, 0.16, 0.60, 0.55))
FALL = 0.014                # how steeply the plain comes down from the mountains


def wash_direction(p) -> float:
    """The bearing the washes run toward: down from the mountains that close the view, passing the viewer aslant."""
    return (p.view_direction + 180.0 + 24.0) % 360.0


def washes(x, y, p, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far washes have cut into the plain, as a share of ``relief``; 1 on their sandy floors; and 1 on their banks."""
    down, side = _axes(x, y, wash_direction(p))
    fs = p.feature_size
    width = 0.055 * fs * (0.5 + p.washes)
    cut, floor, bank = (np.zeros(np.shape(x)) for _ in range(3))

    def main_way(down, side):
        """How far aside the main washes swing. The smaller ones follow, so that they run into them at a narrow angle and not across."""
        return fs * WASHES[0][3] * fbm2(down / fs * 0.36, side / fs * 0.55, seed + 1201, 2, gain=0.45)

    for k, (apart, wide, deep, wander, share) in enumerate(WASHES):
        s = seed + 1201 + 37 * k
        lam = apart * fs
        u, v = down / lam, side / lam

        def count(u, v, k=k, s=s, lam=lam, wander=wander):
            own = 0.45 * wander * fbm2(u * 0.36, v * 0.55, s, 2, gain=0.45) if k else 0.0
            return v + main_way(u * lam, v * lam) / lam + own + 0.055 * noise2(u * 1.9, v * 1.4, s + 5)

        # The stage lies on dry ground: beside a main wash, and between two of the smaller ones.
        at = (0.17, 0.62, 0.5, 0.5)[k] - float(count(np.zeros(1), np.zeros(1))[0])
        d = 0.02
        here = count(u, v)
        steep = np.hypot((count(u + d, v) - here) / d, (count(u, v + d) - here) / d)
        away = np.abs(here + at - np.round(here + at)) * lam / np.maximum(steep, 0.3)
        some = noise2(u * 0.5 + 3.0, v * 0.7, s + 9)
        there = np.clip(0.5 + 1.5 * (share - 0.5) + 1.6 * some, 0.0, 1.0) if share < 1.0 else np.clip(0.85 + 0.5 * some, 0.4, 1.0)
        w = np.maximum(0.5 * wide * width * (0.7 + 0.9 * np.clip(noise2(u * 0.8, v * 0.8, s + 11) + 0.4, 0.0, 1.0)) * (0.4 + 0.6 * there), 0.01)
        dip = deep * there * min(2.0 * p.washes, 1.0)
        # One bank stands steeper than the other, and which one changes along the way.
        slack = 0.9 * dip * p.relief * (1.5 + 1.0 * noise2(u * 0.7, v * 0.7 + 7.0, s + 13)) + 0.05 * w
        inside = 1.0 - smoothstep(0.0, 1.0, (away - w) / np.maximum(2.0 * slack, 0.02))
        own = dip * (0.68 * inside + 0.32 * np.exp(-((away / (4.5 * w)) ** 2)))
        cut = _higher(cut, own, 0.02)
        floor = np.maximum(floor, (1.0 - smoothstep(0.75, 1.15, away / w)) * smoothstep(0.10, 0.45, there) * min(4.0 * p.washes, 1.0))
        bank = np.maximum(bank, 4.0 * inside * (1.0 - inside) * there)
    return cut, floor, bank


def plain(x, y, cell, p, seed: int) -> tuple[np.ndarray, dict]:
    """Height to add to the wide land for a stony plain with dry washes, and its layers: ``wash`` (1 on a sandy floor) and ``stony``
    (how much of the ground gravel and stones cover, 0 to 1)."""
    down, side = _axes(x, y, wash_direction(p))
    cut, floor, bank = washes(x, y, p, seed)
    z = -FALL * down - p.relief * cut
    # Old ground between the washes is nearly even: long swells, and low mounds of blown earth.
    z = z + 0.16 * p.relief * p.roughness * fbm2(x / (0.42 * p.feature_size), y / (0.42 * p.feature_size), seed + 1301, 2)
    keep = smoothstep(0.2, 0.5, 4.2 / cell)
    if np.any(keep > 0.0):
        lumps = noise2(x / 4.2, y / 4.2, seed + 1302)
        z = z + keep * p.roughness * 0.13 * np.clip(lumps - 0.12, 0.0, None) * (1.0 - floor)
    # Floods leave bars of gravel along a floor, drawn out in the direction of flow.
    keep = smoothstep(0.2, 0.5, 1.6 / cell)
    bars = noise2(down / 11.0, side / 1.7, seed + 1303)
    if np.any(keep > 0.0):
        z = z + keep * floor * 0.075 * bars
    mature = np.clip(0.62 + 0.9 * fbm2(down / (0.55 * p.feature_size), side / (0.28 * p.feature_size), seed + 1304, 3), 0.0, 1.0)
    stony = np.clip(0.45 + 0.75 * mature - 0.25 * bank, 0.0, 1.0) * (1.0 - floor)
    stony = stony + floor * np.clip(0.18 + 0.75 * bars, 0.0, 0.7)
    return z, {"wash": floor.astype(np.float32), "stony": stony.astype(np.float32)}


# -------------------------------------------------------------------------------------- the sand sea

def _ridges(down, side, high, steep: float, seed: int, wander: float, start: float, tall: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """One set of dunes one unit apart and up to ``high`` units high: heights, and a measure of open ground, 1 in the lanes between
    the dunes and low on their windward sides, 0 on crests and slip faces.

    ``steep`` is the slope at which sand comes to rest. The windward side climbs slowly to a crest, and behind it the sand lies
    at that slope, whatever way the crest turns. The origin lies at the part ``start`` of the way from the foot of a windward side to its
    crest, on a dune that is higher by ``tall`` than the noise would have it."""
    def swell(u, v):
        return fbm2(v * 0.42 + 4.0, u * 0.36, seed + 7, 2) + tall * np.exp(-(u * u + v * v) / 1.7)

    def count(u, v):
        return u + wander * fbm2(v * 0.46, u * 0.30, seed, 3, gain=0.36) + 0.030 * wander * noise2(v * 2.1, u * 1.1, seed + 77)

    def form(u, v):
        """Number of dunes up to a point, height there, and the share of the way from crest to crest that is slip face."""
        d = 0.02
        here, east, north, both = count(u, v), count(u + d, v), count(u, v + d), count(u + d, v + d)
        rate = np.hypot((east - here) / d, (north - here) / d)                                   # dunes per unit across the crest
        # Where crests draw together or fan out, the slope would come out steeper than sand can lie, so it is laid lower there.
        change = np.hypot(np.hypot((count(u + 2 * d, v) - east) / d, (both - east) / d) - rate, np.hypot((both - north) / d, (count(u, v + 2 * d) - north) / d) - rate) / d
        h = high * (0.06 + 1.14 * smoothstep(-0.50, 0.62, swell(u, v)))
        # A dune can only be as high as the room up to the next one lets its slip face reach.
        room = 0.44 * steep / np.maximum(rate, 0.2)
        h = h * room / (h ** 4 + room ** 4) ** 0.25
        share = h * rate / steep
        return here, h, share * (1.0 + np.minimum(1.3 * share * change / np.maximum(rate, 0.2) ** 2, 1.0))

    zero, _, slip = (float(v[0]) for v in form(np.zeros(1), np.zeros(1)))
    here, h, share = form(down, side)
    turn = here - zero + start * (1.0 - slip)
    turn = turn - np.floor(turn)
    up = np.clip(turn / (1.0 - share), 0.0, 1.0)
    climb = 0.62 * (0.5 - 0.5 * np.cos(np.pi * up)) + 0.38 * up ** 1.7
    behind = turn > 1.0 - share
    fall = np.clip((1.0 - turn) / np.maximum(share, 1e-6), 0.0, 1.0)
    return np.where(behind, fall, climb) * h, np.where(behind, smoothstep(0.15, 0.0, fall), smoothstep(0.96, 0.72, up))


def dune_field(x, y, p, seed: int) -> np.ndarray:
    """Heights of a sand sea in meters."""
    fs = p.feature_size
    steep = np.tan(np.radians(0.97 * p.talus_angle))
    down, side = _axes(x, y, p.wind_direction)
    # The stage lies on a crest, from where one sees along it and down on both sides.
    z, free = _ridges(down / fs, side / fs, p.relief / fs, steep, seed + 1401, 1.05, 0.97, 0.55)
    z = z * fs
    if p.dune_crossing > 0.0:
        # Wind that changes with the seasons builds a second set, and where the two meet stand peaks with several arms.
        d2, s2 = _axes(x, y, p.wind_direction + 67.0)
        lam = 1.55 * fs
        second, free2 = _ridges(d2 / lam, s2 / lam, 1.15 * p.relief / lam, steep, seed + 1431, 0.9, 0.12, -0.4)
        second = second * lam - (1.05 - p.dune_crossing) * p.relief * (0.55 + 0.45 * fbm2(x / (3.0 * fs), y / (3.0 * fs), seed + 1441, 2))
        soft = 0.10 * p.relief
        which = 0.5 + 0.5 * (second - z) / np.sqrt((second - z) ** 2 + soft * soft)
        free = free + (free2 - free) * which
        z = _higher(z, second, soft)
    if p.roughness > 0.0:
        # Small dunes ride on the backs of the large ones, and none on a slip face.
        lam = 0.15 * fs
        d3, s3 = _axes(x, y, p.wind_direction + 12.0)
        small, _ = _ridges(d3 / lam, s3 / lam, 0.085, steep, seed + 1461, 0.85, 0.35)
        z = z + p.roughness * small * lam * free * smoothstep(-0.20, 0.45, fbm2(x / fs * 0.9, y / fs * 0.9, seed + 1471, 2))
    return z + 0.30 * p.relief * fbm2(x / (4.6 * fs), y / (4.6 * fs), seed + 1481, 2)


def sand_sea(x, y, cell, p, seed: int) -> tuple[np.ndarray, dict]:
    """Height to add to the wide land for a sand sea."""
    if np.all(cell < 0.03 * p.feature_size):
        return dune_field(x, y, p, seed), {}
    # A cell far away holds a good part of a dune: take the mean of it and not the height at its corner.
    parts = [dune_field(x + a * cell, y + b * cell, p, seed) for a in (-0.25, 0.25) for b in (-0.25, 0.25)]
    return sum(parts) / 4.0, {}
