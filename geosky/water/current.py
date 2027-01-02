"""The moving surface of a river: waves that stand over the shallows, and ripples, swirls and foam that the water carries along. NumPy only.

A river does not slide past as one sheet. Over a shallow bed it raises waves that stay where they are while the water runs through them: a wave
stands still when it runs up the river just as fast as the river carries it down, so its length follows from the speed there (Lord Kelvin, "On
stationary waves in flowing water", 1886). The small unrest between them goes along with the water, fast in the middle and slowly along the banks, and
fades while new unrest comes up from the bed.

Both are laid down as many small groups of waves, each with its own place, length and direction (after C. Yuksel, D. House and J. Keyser, "Wave particles",
ACM Transactions on Graphics 26, 2007). A group that goes along is born at a place and a moment that follow from the seed, so the surface at any time is worked out
without the pictures before it.
"""

from __future__ import annotations

import numpy as np

from ..ground.terrain_noise import hash2, noise2
from .stream import Flow
from .waves import GRAVITY, ease


def _groups_at(x, y, spacing, cx, cy, kx, ky, high, phase, wide) -> tuple[np.ndarray, np.ndarray]:
    """Sum of wave groups at points: the height in meters, and the square of the height that the groups there have on average.

    All groups of one call are about as ``wide``."""
    out, power = np.zeros(x.size), np.zeros(x.size)
    if not cx.size or not x.size:
        return out, power
    size = float(wide.max())
    x0, y0 = min(x.min(), cx.min()) - size, min(y.min(), cy.min()) - size
    across = int((max(x.max(), cx.max()) - x0) / size) + 3
    cell = ((y - y0) / size).astype(np.int64) * across + ((x - x0) / size).astype(np.int64)
    order = np.argsort(cell, kind="stable")
    ordered = cell[order]
    px, py, sp = x[order], y[order], spacing[order]
    gi, gj = ((cx - x0) / size).astype(np.int64), ((cy - y0) / size).astype(np.int64)
    total, energy = np.zeros(x.size), np.zeros(x.size)
    for dj in (-1, 0, 1):
        row = (gj + dj) * across + gi
        start, stop = np.searchsorted(ordered, row - 1, "left"), np.searchsorted(ordered, row + 1, "right")
        count = stop - start
        some = np.flatnonzero(count > 0)
        if not some.size:
            continue
        ends = np.cumsum(count[some])
        for part in np.array_split(np.arange(some.size), max(1, int(ends[-1] // 3000000) + 1)):
            g = some[part]
            if not g.size:
                continue
            c = count[g]
            who = np.repeat(g, c)
            at = np.repeat(start[g] - np.concatenate([[0], np.cumsum(c)[:-1]]), c) + np.arange(int(c.sum()))
            dx, dy = px[at] - cx[who], py[at] - cy[who]
            r2 = (dx * dx + dy * dy) / wide[who] ** 2
            inside = np.flatnonzero(r2 < 1.0)
            if not inside.size:
                continue
            who, at, dx, dy, r2 = who[inside], at[inside], dx[inside], dy[inside], r2[inside]
            k = np.hypot(kx[who], ky[who])
            seen = ease(3.0, 5.5, 2.0 * np.pi / k / np.maximum(sp[at], 1e-4))
            window = (1.0 - r2) ** 2 * high[who] * seen
            a = kx[who] * dx + ky[who] * dy + phase[who]
            # A wave of water is a little sharper at the crest than in the trough.
            total += np.bincount(at, window * (np.cos(a) + 0.20 * np.cos(2.0 * a)), x.size)
            energy += np.bincount(at, 0.5 * window ** 2, x.size)
    out[order], power[order] = total, energy
    return out, power


def _lattice(flow: Flow, step: float, seed: int):
    """Places about ``step`` meters apart where there is water, each with numbers of its own that do not depend on the size of the grid."""
    d = flow.depth
    far = d.cell * (d.values.shape[0] - 1)
    i, j = np.meshgrid(np.arange(int(np.floor(d.x0 / step)), int(np.ceil((d.x0 + far) / step)) + 1),
                       np.arange(int(np.floor(d.y0 / step)), int(np.ceil((d.y0 + far) / step)) + 1))
    i, j = i.ravel(), j.ravel()
    x, y = (i + hash2(i, j, seed, 1)) * step, (j + hash2(i, j, seed, 2)) * step
    wet = d.at(x, y, outside=0.0) > 0.03
    return x[wet], y[wet], i[wet], j[wet]


def strength(speed, depth) -> np.ndarray:
    """How rough a river is over its bed, 0 in a still pool and 1 in a lively riffle: by its speed against that of its own waves (the number of
    Froude) and by how shallow it is."""
    froude = speed / np.sqrt(GRAVITY * np.maximum(depth, 0.05))
    return ease(0.22, 0.75, froude) * ease(0.15, 0.60, speed) * (0.45 + 0.55 * ease(1.0, 0.25, depth))


def standing(flow: Flow, x, y, spacing, time: float, seed: int, liveliness: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Waves that stay in place over the bed at points: height in meters, and how strongly they stand there (mean square height)."""
    total, power = np.zeros(x.size), np.zeros(x.size)
    for number, (step, short, long) in enumerate(((0.42, 0.20, 0.65), (0.85, 0.65, 1.7), (2.0, 1.7, 4.5))):
        cx, cy, i, j = _lattice(flow, step, seed + 5900 + number)
        u, v = flow.at(cx, cy)
        speed, depth = np.hypot(u, v), flow.depth.at(cx, cy)
        # Waves that stand at a slant feel only a part of the speed, and are shorter.
        turn = (hash2(i, j, seed, 11 + number) - 0.5) * 2.0
        turn = np.sign(turn) * np.abs(turn) ** 2.0 * 0.95
        against = speed * np.cos(turn)
        length = 2.0 * np.pi * against ** 2 / GRAVITY * (0.85 + 0.3 * hash2(i, j, seed, 21 + number))
        # In water this shallow the waves are slower than in deep water, so those that stand are longer.
        length = length * (1.0 + 0.8 * ease(0.5, 0.95, speed / np.sqrt(GRAVITY * np.maximum(depth, 0.05))))
        rough = strength(speed, depth)
        used = np.flatnonzero((length > short) & (length <= long) & (rough > 0.02))
        if not used.size:
            continue
        cx, cy, i, j, turn, length, rough = (w[used] for w in (cx, cy, i, j, turn, length, rough))
        bearing = np.arctan2(v[used], u[used]) + turn
        k = 2.0 * np.pi / length
        rate = np.sqrt(GRAVITY * k) * (0.22 + 0.25 * hash2(i, j, seed, 31 + number))
        # They stand, but not still: each swells and sinks and sways back and forth.
        alive = 0.62 + 0.38 * np.sin(rate * time + 6.28 * hash2(i, j, seed, 41 + number))
        phase = 6.28 * hash2(i, j, seed, 51 + number) + 0.55 * np.sin(0.7 * rate * time + 6.28 * hash2(i, j, seed, 61 + number))
        high = liveliness * 0.048 * length * rough * alive * (0.5 + hash2(i, j, seed, 71 + number))
        wide = np.minimum(1.25 * length + 0.10, 1.3 * long)
        h, p = _groups_at(x, y, spacing, cx, cy, k * np.cos(bearing), k * np.sin(bearing), high, phase, wide)
        total, power = total + h, power + p
    return total, power


def carried(flow: Flow, x, y, spacing, time: float, seed: int, liveliness: float = 1.0, rougher=None) -> np.ndarray:
    """The unrest that goes along with the water, in meters: swirls that come up from the bed and ripples that run over them.

    ``rougher(x, y)`` gives places where there is more of it, such as behind stones."""
    total = np.zeros(x.size)
    for number, (step, short, long, life) in enumerate(((0.36, 0.16, 0.40, 1.5), (0.75, 0.40, 1.1, 2.4), (1.9, 1.1, 2.8, 4.0))):
        cx, cy, i, j = _lattice(flow, step, seed + 5950 + number)
        # Every group lives through its own short lives, one after the other, and starts each at another place nearby.
        clock = time / life + hash2(i, j, seed, 101 + number)
        turn_, age = np.floor(clock).astype(np.int64), clock - np.floor(clock)
        dice = lambda salt: hash2(i + 7919 * turn_, j - 6367 * turn_, seed, salt + number)
        cx, cy = cx + (dice(111) - 0.5) * step, cy + (dice(121) - 0.5) * step
        u, v = flow.at(cx, cy)
        speed, depth = np.hypot(u, v), flow.depth.at(cx, cy, outside=0.0)
        more = 0.0 if rougher is None else rougher(cx, cy)
        rough = 0.10 * ease(0.05, 0.5, speed) + 0.75 * strength(speed, depth) + 1.1 * more
        used = np.flatnonzero((depth > 0.03) & (rough > 0.02))
        if not used.size:
            continue
        pick = lambda w: w[used]
        length = pick(short * (long / short) ** dice(131))
        bearing, k = pick(6.28 * dice(141)), 2.0 * np.pi / length
        seconds = (pick(age) - 0.5) * life
        gx, gy = flow.back(cx[used], cy[used], -seconds, steps=4)
        # They run over the water as well, but are overtaken by it.
        own = 0.14 * np.sqrt(GRAVITY / k)
        gx, gy = gx + own * np.cos(bearing) * seconds, gy + own * np.sin(bearing) * seconds
        fade = np.sin(np.pi * pick(age)) ** 1.5
        high = liveliness * 0.026 * length * pick(rough) * fade * (0.5 + pick(dice(151)))
        h, _ = _groups_at(x, y, spacing, gx, gy, k * np.cos(bearing), k * np.sin(bearing), high, pick(6.28 * dice(161)), 1.15 * length)
        total += h
    return total


def flecks(flow: Flow, x0: float, y0: float, reach: float, time: float, seed: int, density: float, sources=None, life: float = 14.0) -> tuple[np.ndarray, np.ndarray]:
    """Small rafts of foam afloat on the current: their places (n, 2) and radii in meters. They gather in threads, since each batch comes off one place.

    ``sources(x, y)`` is the share of white water at places, where more of them begin."""
    step = 2.6
    cx, cy, i, j = _lattice(flow, step, seed + 5990)
    near = np.hypot(cx - x0, cy - y0) < reach + 12.0
    cx, cy, i, j = (w[near] for w in (cx, cy, i, j))
    if not cx.size:
        return np.zeros((0, 2)), np.zeros(0)
    white = np.zeros(cx.size) if sources is None else sources(cx, cy)
    spots, sizes = [], []
    many = int(np.ceil(14 * density))
    for n in range(many):
        clock = time / life + hash2(i, j, seed, 200) + 0.055 * n + 0.02 * hash2(i, j + 31 * n, seed, 201)
        turn, age = np.floor(clock).astype(np.int64), clock - np.floor(clock)
        own = hash2(i + 7919 * turn, j + 31 * n, seed, 202)
        chance = 0.05 + 0.9 * white
        begins = hash2(i + 7919 * turn, j - 6367 * turn, seed, 203) < chance
        used = np.flatnonzero(begins)
        if not used.size:
            continue
        sx = cx[used] + 0.16 * (hash2(i[used], j[used] + n, seed, 204) - 0.5)
        sy = cy[used] + 0.16 * (hash2(i[used], j[used] + n, seed, 205) - 0.5)
        x, y = flow.back(sx, sy, -age[used] * life, steps=14)
        size = 0.006 * 4.0 ** own[used] * np.minimum(1.0, 6.0 * age[used]) * ease(1.0, 0.7, age[used])
        spots.append(np.stack([x, y], axis=1))
        sizes.append(size)
    spots, sizes = np.concatenate(spots), np.concatenate(sizes)
    good = (flow.depth.at(spots[:, 0], spots[:, 1], outside=0.0) > 0.03) & (sizes > 0.001) & (np.hypot(spots[:, 0] - x0, spots[:, 1] - y0) < reach)
    return spots[good], sizes[good]


def drift(flow: Flow, x, y, time: float, seed: int, turn_over: float = 1.7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two places for each point that the water there came from, and the share of the second. A pattern laid out by them goes along with the water; each fades out
    before the differences in speed have drawn it out of shape, and the other takes over."""
    when = time / turn_over + 1.3 * noise2(x / 9.0, y / 9.0, seed + 5871)
    first, second = when - np.floor(when), (when + 0.5) - np.floor(when + 0.5)
    places = []
    for age, number in ((first, np.floor(when)), (second, np.floor(when + 0.5) + 0.5)):
        bx, by = flow.back(x, y, age * turn_over, steps=3)
        # Each round looks at another part of the pattern, so that it does not come back.
        places.append(np.stack([bx + 3.71 * (number % 17.0), by + 2.33 * (number % 13.0)], axis=1))
    return places[0], places[1], np.abs(2.0 * first - 1.0)
