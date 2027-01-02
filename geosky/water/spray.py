"""Spray: drops and shreds of foam that breaking waves throw into the air. NumPy only.

The edge of white water is never clean, because over it there is always water in the air. Each drop here belongs to one crest and one place
on its way in. It leaves when the crest breaks there, flies as a stone does, and is gone when it falls back, so where the drops are at a moment
follows from the seed and the time alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import profile
from .waves import GRAVITY, ease

LONGEST = 1.3             # seconds the longest flight takes


@dataclass
class Drops:
    """Drops in the air: ``points`` (n, 3) in meters and their ``radii``."""

    points: np.ndarray
    radii: np.ndarray

    def joined(self, other: "Drops") -> "Drops":
        return Drops(np.concatenate([self.points, other.points]), np.concatenate([self.radii, other.radii]))


NONE = Drops(np.zeros((0, 3)), np.zeros(0))


def sizes(rng, count: int, least: float = 0.002, most: float = 0.020) -> np.ndarray:
    """Radii: many small drops, and a few shreds of foam ten times as large."""
    return least * (most / least) ** (rng.random(count) ** 2.4)


def flight(start, speed, age) -> np.ndarray:
    """Places of drops ``age`` seconds after they left ``start`` with ``speed`` (both (n, 3)). The air holds small ones back a little."""
    age = np.asarray(age)[:, None]
    eased = (1.0 - np.exp(-0.9 * age)) / 0.9
    out = start + speed * eased
    out[:, 2] -= 0.5 * GRAVITY * age[:, 0] ** 2 * 0.92
    return out


def off_breakers(surf, level: float, eye, amount: float = 1.0, density: float = 1500.0) -> Drops:
    """Drops over the surf (a :class:`geosky.water.breakers.Breakers`) in front of the viewpoint ``eye``. ``density`` is how many may
    leave each meter of a crest in a second where it breaks hardest."""
    if amount <= 0.0:
        return NONE
    when = surf.beach.when
    half, step = 0.84 * surf.reach, 2.0
    along = np.arange(-half, half + step, step)
    inward = np.linspace(-half, half, 2 * when.values.shape[0])
    dx, dy = -surf.along[1], surf.along[0]                         # unit vector square to the crests
    px = surf.middle[0] + along[:, None] * surf.along[0] + inward * dx
    py = surf.middle[1] + along[:, None] * surf.along[1] + inward * dy
    table = when.at(px, py)
    if table[:, -1].mean() < table[:, 0].mean():
        table, inward = table[:, ::-1], inward[::-1]
    table = np.maximum.accumulate(table, axis=1) + 1e-7 * np.arange(table.shape[1])
    # For every place along the crests and every tenth of a second: how far in a crest has come.
    low = float(np.floor(table.min()))
    clock = np.arange(low, float(table.max()), 0.1)
    inverse = np.stack([np.interp(clock, row, inward) for row in table])
    s0 = surf.middle[0] * surf.along[0] + surf.middle[1] * surf.along[1]
    half_view = np.radians(0.5 * eye.width + 3.0)

    def place(at, moment):
        a, m = np.clip((at + half) / step, 0.0, along.size - 1.000001), np.clip((moment - low) * 10.0, 0.0, clock.size - 1.000001)
        i, j = a.astype(np.int64), m.astype(np.int64)
        u, v = a - i, m - j
        far = (inverse[i, j] * (1 - v) + inverse[i, j + 1] * v) * (1 - u) + (inverse[i + 1, j] * (1 - v) + inverse[i + 1, j + 1] * v) * u
        return surf.middle[0] + at * surf.along[0] + far * dx, surf.middle[1] + at * surf.along[1] + far * dy

    def in_view(x, y, more=0.0):
        away = np.hypot(x - eye.x, y - eye.y)
        off = np.abs(np.angle(np.exp(1j * (np.arctan2(x - eye.x, y - eye.y) - np.radians(eye.bearing)))))
        return ((off < half_view + more) | (away < 20.0 * more)) & (surf.edge(x, y) > 0.3), away

    # Stretches of the shore and seconds of the way in where a wave of any size may break in view.
    wide, strips = 8.0, int(2.0 * half / 8.0)
    seconds = int(clock[-1] - low) + 1
    ga, gm = np.meshgrid(-half + wide * (np.arange(2 * strips) + 0.5) / 2.0, low + 0.25 * np.arange(4 * seconds), indexing="ij")
    gx, gy = place(ga.ravel(), gm.ravel())
    some = np.zeros(gx.size, bool)
    for size in (0.4, 0.8, 1.2, 1.8):
        _, one, counts, two, _ = surf._look_up(np.full(gx.size, size), gx, gy)
        stage = np.where(counts > 0.5, one, two)
        some |= (stage > 0.5) & (stage < 7.0)
    some &= in_view(gx, gy, 0.15)[0]
    live = some.reshape(strips, 2, seconds, 4).any(axis=(1, 3))
    made = []
    count = int(density * amount * wide)
    for number in range(int(np.floor((surf.time - clock[-1]) / surf.period)) - 1, int(np.ceil((surf.time - low) / surf.period)) + 2):
        base = surf.time - number * surf.period - low
        for block in range(max(int(np.floor(base - 0.6 * surf.period - LONGEST)), 0), min(int(np.floor(base + 0.6 * surf.period)), seconds - 1) + 1):
            for strip in np.flatnonzero(live[:, block]):
                # A stretch and a second are drawn with their own dice, so a drop is the same one in every picture.
                rng = np.random.default_rng([surf.seed & 0x7FFFFFFF, 7300, number + 100000, block, int(strip)])
                at, moment = -half + wide * (strip + rng.random(count)), low + block + rng.random(count)
                late, size = surf.crest(np.full(count, float(number)), at + s0)
                age = surf.time - (number + late) * surf.period - moment
                keep = (age > 0.0) & (age < LONGEST)
                if not keep.any():
                    continue
                dice, radii = rng.random((count, 5)), sizes(rng, count)
                made.append(tuple(v[keep] for v in (at, moment, size, age, dice, radii)))
    if not made:
        return NONE
    at, moment, size, age, dice, radii = (np.concatenate(v) for v in zip(*made))
    x, y = place(at, moment)
    tall, one, counts, two, thrown = surf._look_up(size, x, y)
    stage = np.where(counts > 0.5, one, two)
    # Most where the sheet lands, some off a bore for as long as it runs.
    burst = ease(0.75, 1.15, stage) * (ease(2.6, 1.3, stage) * (0.45 + 0.55 * thrown) + 0.16 * ease(6.0, 2.0, stage))
    # A sheet of water that is thrown far frays along its edge while it is in the air.
    lip = ease(0.5, 0.9, thrown) * (stage > 0.0) * ease(0.25, 0.6, stage) * ease(1.05, 0.95, stage)
    burst = np.maximum(burst, 0.8 * lip)
    seen, away = in_view(x, y)
    kept = np.flatnonzero(seen & (dice[:, 0] < burst * np.clip(tall, 0.0, 1.6)) & (tall > 0.15) & (away > 1.0))
    if not kept.size:
        return NONE
    tall, x, y, dice, radii, age, away, stage, lip = (v[kept] for v in (tall, x, y, dice, radii, age, away, stage, lip))
    ex, ey, pace = (w.at(x, y) for w in (surf.beach.east, surf.beach.north, surf.beach.pace))
    fast = np.sqrt(GRAVITY * tall)
    hard = 0.45 + 0.75 * ease(2.4, 1.1, stage)
    forward = 0.05 + 1.15 * dice[:, 1]
    start = np.stack([x + ex * forward * tall, y + ey * forward * tall, level + tall * (0.80 - 0.50 * forward + 0.15 * dice[:, 2])], axis=1)
    up = fast * hard * (0.10 + 0.95 * dice[:, 2] ** 2.2)
    ahead = pace * (0.80 + 0.50 * dice[:, 3])
    aside = fast * 0.55 * (dice[:, 4] - 0.5)
    edge = np.flatnonzero((lip > 0.0) & (stage < 1.0))
    if edge.size:
        # These leave the tip of the sheet with the speed it has there.
        h, t, falls = tall[edge], stage[edge], profile.fall_time(tall[edge])
        out = profile.THROWS * t - 0.10 * dice[edge, 1]
        start[edge] = np.stack([x[edge] + ex[edge] * out * h, y[edge] + ey[edge] * out * h, level + h * (1.0 - profile.FALLS * t ** 2 + 0.06 * (dice[edge, 2] - 0.5))], axis=1)
        ahead[edge] = pace[edge] + profile.THROWS * h / falls * (0.75 + 0.45 * dice[edge, 3])
        up[edge] = -2.0 * profile.FALLS * t * h / falls + fast[edge] * (0.45 * dice[edge, 2] - 0.05)
        aside[edge] *= 0.5
        radii[edge] = 0.0012 + 0.14 * (radii[edge] - 0.002)           # fine drops: nothing here has been beaten into foam yet
    places = flight(start, np.stack([ex * ahead - ey * aside, ey * ahead + ex * aside, up], axis=1), age)
    drawn, radii = _as_seen(radii, away, eye, dice[:, 3])
    above = (places[:, 2] > level + 0.05 * tall) & drawn
    return Drops(places[above], radii[above])


def _as_seen(radii, away, eye, dice) -> tuple[np.ndarray, np.ndarray]:
    """Which drops are drawn and how large. Drops too small for the eye to part from each other are drawn half a pixel wide or more, and fewer of them."""
    least = 0.30 * np.radians(eye.pixel) * away
    return np.modf(dice * 7919.0)[0] * least < radii, np.maximum(radii, least)


def off_things(things, surf, level: float, eye, amount: float = 1.0, density: float = 1400.0) -> Drops:
    """Drops that waves throw up where they run into rocks and trunks (:mod:`geosky.water.things`). ``density`` is how many leave each meter of a rock's front when
    a wave a meter high hits it."""
    if amount <= 0.0:
        return NONE
    made, beach = [], surf.beach
    for one in things:
        here = np.array([one.x]), np.array([one.y])
        away = float(np.hypot(one.x - eye.x, one.y - eye.y))
        if one.size < 0.2 or float(surf.edge(*here)[0]) < 0.5 or float(surf.open_sea(*here)[0]) > 0.6:
            continue
        ex, ey, pace = (float(w.at(*here)[0]) for w in (beach.east, beach.north, beach.pace))
        size = max(np.hypot(ex, ey), 1e-6)
        ex, ey = ex / size, ey / size
        ring = one.ring()
        out = ring - [one.x, one.y]
        front = np.flatnonzero((out @ [ex, ey]) < -0.35 * np.linalg.norm(out, axis=1))
        if not front.size:
            continue
        s = np.array([one.x * surf.along[0] + one.y * surf.along[1]])
        count = (surf.time - float(beach.when.at(*here)[0])) / surf.period
        for number in np.floor(count + 0.5) + np.arange(-1.0, 2.0):
            late, big = surf.crest(np.array([number]), s)
            tall, first, counts, second, _ = (float(v[0]) for v in surf._look_up(big, *here))
            since = float((count - number - late)[0]) * surf.period + one.size / max(pace, 0.5)
            if tall < 0.12 or not 0.0 < since < LONGEST + 0.5:
                continue
            # Water that has broken comes as a wall; a round wave only washes up the stone.
            hard = (0.45 + 0.55 * ease(0.2, 1.2, first if counts > 0.5 else second)) * min(one.tall / (0.5 * tall), 1.0)
            rng = np.random.default_rng([surf.seed & 0x7FFFFFFF, 7400, int(number) + 100000, one.number])
            n = int(min(density * amount * tall * hard * 2.0 * one.size, 9000))
            pick, dice, radii = front[rng.integers(0, front.size, n)], rng.random((n, 5)), sizes(rng, n)
            age = since - 0.45 * dice[:, 0] ** 1.5
            # It shoots up in a few jets, not as an even curtain.
            jets = 0.35 + 0.65 * rng.random(72)[pick]
            up = np.sqrt(2.0 * GRAVITY * 1.5 * tall * hard * jets) * (0.25 + 0.75 * dice[:, 1] ** 0.7)
            far = np.linalg.norm(out[pick], axis=1)
            normal = out[pick] / far[:, None]
            push = (0.15 + 0.75 * dice[:, 2]) * np.sqrt(GRAVITY * tall) * 0.6
            speed = np.stack([normal[:, 0] * push + 0.35 * pace * ex + 0.7 * (dice[:, 3] - 0.5), normal[:, 1] * push + 0.35 * pace * ey + 0.7 * (dice[:, 4] - 0.5), up], axis=1)
            start = np.column_stack([ring[pick] + 0.04 * normal, level + tall * (0.1 + 0.5 * dice[:, 2])])
            live = age > 0.0
            places = flight(start[live], speed[live], age[live])
            drawn, wide = _as_seen(radii[live], away, eye, dice[live, 3])
            over = (places[:, 2] > level) & drawn
            made.append((places[over], wide[over]))
    return Drops(*(np.concatenate(v) for v in zip(*made))) if made else NONE
