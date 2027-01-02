"""What stands in the water: stones, trunks and stems, each as its outline at the waterline, and what the water does around it. NumPy only.

* In still water the small waves that wind or a breath of air drive against a stone are thrown back from it, so it stands in a faint
  ring, and behind it, away from the wind, lies a patch that the wind does not reach.
* In the sea every wave piles up in front of a stone, closes behind it and leaves it in a skirt of foam, and the stone sheds water for seconds after.
* In a river the water is held up in front of a stone (by the height that its speed is worth, after Bernoulli), runs down past its sides, and leaves a
  hollow and two diagonal waves behind it, which spread and die away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ground.terrain_noise import noise2
from .waves import GRAVITY, ease

SIDES = 72


@dataclass
class Thing:
    """One thing in the water: the middle of its outline and how far it goes in each of :data:`SIDES` directions, counted from the east."""

    x: float
    y: float
    radii: np.ndarray
    tall: float = 1.0                 # meters it stands out of the water
    number: int = 0

    @classmethod
    def round(cls, x: float, y: float, radius: float, tall: float = 10.0, number: int = 0) -> "Thing":
        return cls(float(x), float(y), np.full(SIDES, float(radius)), tall, number)

    @property
    def size(self) -> float:
        """Radius of a circle with about the same outline."""
        return float(np.sqrt(np.mean(self.radii ** 2)))

    def ring(self) -> np.ndarray:
        """The outline as points, (:data:`SIDES`, 2)."""
        a = 2.0 * np.pi * np.arange(SIDES) / SIDES
        return np.stack([self.x + self.radii * np.cos(a), self.y + self.radii * np.sin(a)], axis=1)

    def outside(self, x, y) -> np.ndarray:
        """Distance from the outline in meters, below 0 inside it."""
        dx, dy = np.asarray(x, np.float64) - self.x, np.asarray(y, np.float64) - self.y
        far = np.hypot(dx, dy)
        turn = (np.arctan2(dy, dx) / (2.0 * np.pi) % 1.0) * SIDES
        i = turn.astype(np.int64) % SIDES
        edge = self.radii[i] + (self.radii[(i + 1) % SIDES] - self.radii[i]) * (turn - np.floor(turn))
        out = np.array(far - edge)
        near = np.abs(out) < 3.0 * self.size
        if np.any(near):
            ring, px, py = self.ring(), np.broadcast_to(dx + self.x, out.shape)[near], np.broadcast_to(dy + self.y, out.shape)[near]
            a, b = ring, np.roll(ring, -1, axis=0)
            best = np.full(px.size, np.inf)
            for (ax, ay), (bx, by) in zip(a, b):
                ex, ey = bx - ax, by - ay
                t = np.clip(((px - ax) * ex + (py - ay) * ey) / max(ex * ex + ey * ey, 1e-12), 0.0, 1.0)
                best = np.minimum(best, (px - ax - t * ex) ** 2 + (py - ay - t * ey) ** 2)
            out[near] = np.sign(out[near]) * np.sqrt(best)
        return out[()]


def section(points: np.ndarray, edges: np.ndarray, level: float, number: int = 0) -> Thing | None:
    """The outline of a mesh (``points`` (n, 3) in the world, ``edges`` (m, 2)) at the height ``level``, or None if it does not go through the water."""
    above = points[:, 2] - level
    if above.max() <= 0.0 or above.min() >= 0.0:
        return None
    a, b = edges[:, 0], edges[:, 1]
    cut = np.flatnonzero((above[a] > 0.0) != (above[b] > 0.0))
    if cut.size < 6:
        return None
    a, b = a[cut], b[cut]
    t = above[a] / (above[a] - above[b])
    x, y = points[a, 0] + t * (points[b, 0] - points[a, 0]), points[a, 1] + t * (points[b, 1] - points[a, 1])
    mx, my = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    far, side = np.hypot(x - mx, y - my), ((np.arctan2(y - my, x - mx) / (2.0 * np.pi) % 1.0) * SIDES).astype(np.int64) % SIDES
    radii = np.zeros(SIDES)
    np.maximum.at(radii, side, far)
    have = np.flatnonzero(radii > 0.0)
    if have.size < 4:
        return None
    radii = np.interp(np.arange(SIDES), np.concatenate([have - SIDES, have, have + SIDES]), np.tile(radii[have], 3))
    return Thing(float(mx), float(my), radii, float(above.max()), number)


def found(objects, feet, level_at, ground_at, eye, most: int = 260, far: float = 260.0) -> list[Thing]:
    """What of a scene stands in the water of ``level_at``: rocks by the outline of their mesh at the waterline, trunks and stems as rounds. The nearest ``most``
    to the viewpoint, up to ``far`` meters away."""
    near_first = []
    for obj in objects:
        corners = np.array([obj.matrix_world @ type(obj.location)(c) for c in obj.bound_box])
        x, y = corners[:, 0].mean(), corners[:, 1].mean()
        level = float(np.ravel(level_at(np.array([x]), np.array([y])))[0])
        away = float(np.hypot(x - eye.x, y - eye.y))
        if np.isfinite(level) and corners[:, 2].min() < level < corners[:, 2].max() and away < far:
            near_first.append((away, obj, level))
    for x, y, radius, *_ in feet:
        level, away = float(np.ravel(level_at(np.array([x]), np.array([y])))[0]), float(np.hypot(x - eye.x, y - eye.y))
        deep = ground_at is None or level > float(np.ravel(ground_at(np.array([x]), np.array([y])))[0])
        if np.isfinite(level) and deep and radius > 0.01 and away < far:
            near_first.append((away, (x, y, radius), level))
    out = []
    for number, (_, what, level) in enumerate(sorted(near_first, key=lambda one: one[0])[:most]):
        if isinstance(what, tuple):
            out.append(Thing.round(*what, number=number))
            continue
        mesh = what.data
        points, edges = np.empty(3 * len(mesh.vertices), np.float32), np.empty(2 * len(mesh.edges), np.int32)
        mesh.vertices.foreach_get("co", points)
        mesh.edges.foreach_get("vertices", edges)
        turn = np.array(what.matrix_world)
        one = section(points.reshape(-1, 3).astype(np.float64) @ turn[:3, :3].T + turn[:3, 3], edges.reshape(-1, 2), level, number)
        if one is not None:
            out.append(one)
    return out


def near(things: list[Thing], x, y, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For points: the distance to the nearest outline (at most ``reach``), the way that leads straight off it as a unit vector, and the
    number of the thing in the list (-1 for none)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    gap, east, north, which = np.full(x.size, float(reach)), np.zeros(x.size), np.zeros(x.size), np.full(x.size, -1)
    for k, one in enumerate(things):
        at = np.flatnonzero((np.abs(x - one.x) < one.radii.max() + reach) & (np.abs(y - one.y) < one.radii.max() + reach))
        if not at.size:
            continue
        d = one.outside(x[at], y[at])
        closer = d < gap[at]
        at, d = at[closer], d[closer]
        gap[at], which[at] = d, k
        h = 0.02 + 0.02 * one.size
        gx = one.outside(x[at] + h, y[at]) - one.outside(x[at] - h, y[at])
        gy = one.outside(x[at], y[at] + h) - one.outside(x[at], y[at] - h)
        size = np.maximum(np.hypot(gx, gy), 1e-9)
        east[at], north[at] = gx / size, gy / size
    return gap, east, north, which


def lee(things: list[Thing], x, y, toward: float) -> np.ndarray:
    """Share of the wind that is left at points behind things, for wind that blows toward the bearing ``toward``: 1 in the open."""
    a = np.radians(toward)
    dx, dy = np.sin(a), np.cos(a)
    left = np.ones(np.size(x))
    for one in things:
        down = (x - one.x) * dx + (y - one.y) * dy
        side = (x - one.x) * dy - (y - one.y) * dx
        long = 7.0 * min(one.tall, 2.0 * one.size) + 2.0 * one.size
        at = np.flatnonzero((down > -0.6 * one.size) & (down < 2.2 * long) & (np.abs(side) < 2.5 * one.size))
        if not at.size:
            continue
        wide = one.size * (1.0 - 0.25 * np.clip(down[at] / long, 0.0, 1.0)) + 0.06 * np.maximum(down[at], 0.0)
        cover = ease(1.15, 0.55, np.abs(side[at]) / wide) * ease(-0.6, 0.2, down[at] / one.size) * np.exp(-np.maximum(down[at], 0.0) / long)
        left[at] *= 1.0 - 0.85 * cover
    return left


@dataclass
class Wash:
    """What waves do around things on a coast, at one moment: added ``rise``, ``foam`` and ``milk``, and a share ``shade`` of the waves that is left."""

    rise: np.ndarray
    foam: np.ndarray
    milk: np.ndarray
    shade: np.ndarray
    froth: np.ndarray = field(default=None)


def surge(things: list[Thing], surf, x, y) -> Wash:
    """The sea around things that stand in the surf or off it (a :class:`geosky.water.breakers.Breakers`)."""
    n = np.size(x)
    wash = Wash(np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n), np.zeros((n, 2)))
    beach, clear = surf.beach, np.ones(n)
    for one in things:
        r = max(one.size, 0.15)
        reach = 2.2 * r + 3.5
        at = np.flatnonzero((np.abs(x - one.x) < r + 2.4 * reach) & (np.abs(y - one.y) < r + 2.4 * reach))
        if not at.size:
            continue
        cx, cy = np.array([one.x]), np.array([one.y])
        ex, ey, pace = (float(w.at(cx, cy)[0]) for w in (beach.east, beach.north, beach.pace))
        size = max(np.hypot(ex, ey), 1e-6)
        ex, ey = ex / size, ey / size
        px, py = x[at] - one.x, y[at] - one.y
        gap = np.maximum(one.outside(x[at], y[at]), 0.0)
        ahead, side = px * ex + py * ey, px * ey - py * ex                 # meters beyond the stone as the waves run, and beside it
        angle = np.arctan2(py, px)
        s = one.x * surf.along[0] + one.y * surf.along[1]
        count = (surf.time - float(beach.when.at(cx, cy)[0])) / surf.period
        rise, white, milk = np.zeros(at.size), np.ones(at.size), np.zeros(at.size)
        drift = np.zeros(at.size)
        for k in range(1, -4, -1):
            number = np.array([np.floor(count + 0.5) + k])
            late, big = surf.crest(number, np.array([s]))
            tall = float(surf._look_up(big, cx, cy)[0][0])
            # The crest reaches the front of the stone first and its back last.
            age = float((count - number - late)[0]) * surf.period - ahead / max(pace, 0.5)
            strong = float(np.clip(tall / 0.5, 0.0, 1.4))
            # Water heaps up in front and is sucked down after.
            front = ease(0.35 * r, -0.9 * r, ahead)
            heap = np.exp(-gap / (0.35 * r + 0.25)) * (ease(-0.9, 0.0, age) * np.exp(-np.maximum(age, 0.0) / 0.8))
            rise += 0.55 * tall * heap * front - 0.22 * tall * np.exp(-gap / (0.5 * r + 0.3)) * ease(0.6, 1.6, age) * np.exp(-np.maximum(age - 1.0, 0.0) / 1.5)
            # The skirt of foam is thrown off and widens, in lobes, and trails away behind.
            old = np.maximum(age, 0.0)
            lobes = 1.0 + 0.55 * noise2(3.0 * np.cos(angle) + 11.0 * one.number + 5.3 * number, 3.0 * np.sin(angle), surf.seed + 5801) + 0.3 * noise2(8.0 * np.cos(angle) + 7.0 * number, 8.0 * np.sin(angle) + 3.0 * one.number, surf.seed + 5802)
            wide = (0.25 + 0.55 * np.sqrt(old) * (0.6 + 0.5 * strong)) * np.clip(lobes, 0.25, 1.9) * (0.5 + 0.35 * r) * (1.0 + 0.9 * ease(0.0, 1.5 * r, ahead))
            skirt = ease(1.25, 0.45, gap / np.maximum(wide, 1e-3)) * ease(-0.35, 0.15, age)
            tail = ease(1.1 * r + 0.25, 0.3 * r, np.abs(side) - 0.10 * np.maximum(ahead, 0.0)) * ease(0.0, r, ahead) * np.exp(-np.maximum(ahead - r, 0.0) / (2.0 * r + 2.0)) * ease(0.0, 0.8, age)
            left = min(strong, 1.0) * (0.62 * np.exp(-old / 2.5) + 0.48 * np.exp(-old / 12.0))
            white *= 1.0 - np.clip(np.maximum(skirt, 0.75 * tail) * left, 0.0, 1.0)
            milk = np.maximum(milk, np.maximum(skirt, tail) * strong * np.exp(-old / 3.0))
            drift += 0.6 * np.sqrt(old) * np.exp(-old / 5.0) * strong
        fades = ease(1.0, 0.7, gap / (2.0 * reach))
        wash.rise[at] += rise * fades
        clear[at] *= 1.0 - (1.0 - white) * fades
        wash.milk[at] = np.maximum(wash.milk[at], milk * fades)
        # Behind it the sea is calmer.
        cover = ease(1.3, 0.5, np.abs(side) / (r + 0.12 * np.maximum(ahead, 0.0))) * ease(-0.2 * r, 0.9 * r, ahead) * np.exp(-np.maximum(ahead, 0.0) / (5.0 * r + 1.0))
        wash.shade[at] = np.minimum(wash.shade[at], 1.0 - 0.7 * cover)
        far = np.maximum(np.hypot(px, py), 1e-6)
        wash.froth[at] += (np.stack([px / far * surf.along[0] + py / far * surf.along[1], py / far * surf.along[0] - px / far * surf.along[1]], axis=1)
                           * (-drift * np.exp(-gap / (r + 1.0)))[:, None])
    wash.foam = 1.0 - clear
    return wash


def wake(things: list[Thing], flow, x, y, time: float, seed: int = 0) -> dict[str, np.ndarray]:
    """A river around things, from its :class:`geosky.water.stream.Flow`: ``rise`` in meters, ``foam``, ``rough`` (how much its unrest grows) and ``calm``
    (share of the waves that is left in the dead water right behind)."""
    n = np.size(x)
    out = {"rise": np.zeros(n), "foam": np.zeros(n), "rough": np.zeros(n), "calm": np.ones(n)}
    for one in things:
        r = max(one.size, 0.06)
        # The water as it comes, a little way upstream of the stone.
        u, v = flow.at(np.array([one.x]), np.array([one.y]))
        around = one.ring() + 2.0 * (one.ring() - [one.x, one.y])
        us, vs = flow.at(around[:, 0], around[:, 1])
        fast = np.hypot(us, vs)
        if not np.any(fast > 0.05):
            continue
        u, v = float(us[fast > 0.05].mean()), float(vs[fast > 0.05].mean())
        speed = np.hypot(u, v)
        if speed < 0.08:
            continue
        ex, ey = u / speed, v / speed
        head = min(1.5 * speed ** 2 / (2.0 * GRAVITY), 0.45, 0.30 * r + 0.02, 0.45 * one.tall + 0.01)           # a stone in the stream meets the quickest water
        long = 16.0 * r + 2.0
        at = np.flatnonzero((np.abs(x - one.x) < long) & (np.abs(y - one.y) < long))
        if not at.size:
            continue
        px, py = x[at] - one.x, y[at] - one.y
        down, side = px * ex + py * ey, px * ey - py * ex
        gap = np.maximum(one.outside(x[at], y[at]), 0.0)
        far = np.maximum(np.hypot(px, py), 1e-6)
        facing = -down / far                                             # 1 straight upstream of it, -1 straight behind
        wobble = 0.10 * np.sin(2.1 * time + 1.7 * one.number) + 0.06 * np.sin(5.3 * time + 0.9 * one.number)
        # Held up in front, drawn down past the shoulders, and a hollow behind.
        pillow = head * 1.15 / (1.0 + (gap / (0.38 * r + 0.04)) ** 2) * ease(6.0 * r + 0.3, r, gap) * ease(-0.1, 0.9, facing) * (1.0 + wobble)
        shoulder = -0.60 * head / (1.0 + (gap / (0.40 * r + 0.05)) ** 2) * ease(4.0 * r + 0.3, r, gap) * ease(0.85, 0.15, np.abs(facing))
        hollow = -0.90 * head * np.exp(-gap / (0.75 * r + 0.04)) * ease(-0.1, -0.85, facing) * (1.0 + 1.5 * wobble)
        rise = pillow + shoulder + hollow
        # Two diagonal waves from the shoulders, each followed by smaller ones.
        length = np.clip(2.0 * np.pi * speed ** 2 / GRAVITY, 0.10, 4.0) * 0.55
        slant = 0.42 + 0.12 * np.sin(1.3 * one.number)
        away = np.abs(side) - 0.85 * r - slant * np.maximum(down + 0.35 * r, 0.0)
        sway = 0.10 * length * noise2(down / (1.3 * length) - 1.1 * time, np.sign(side) * 3.1 + one.number, seed + 5811)
        phase = 2.0 * np.pi * (away + sway) / (0.8 * length)
        arms = np.cos(phase) * np.exp(-np.where(away > 0.0, (away / (0.35 * length)) ** 2, np.maximum(-away, 0.0) / (1.3 * length)))
        reach = ease(-0.5 * r, 0.6 * r, down) * np.exp(-np.maximum(down, 0.0) / (5.5 * r + 0.8))
        rise += 0.55 * head * arms * reach * np.minimum(1.0, 0.25 + r / (0.3 * length + 0.05) * 0.4)
        # A standing wave where the two streams meet again.
        meet = np.exp(-((down - 2.3 * r - 0.3 * length) / (0.35 * length + 0.25 * r)) ** 2 - (side / (0.75 * r + 0.05)) ** 2)
        rise += 0.80 * head * meet * (1.0 + 2.0 * wobble)
        trail = np.exp(-(side / (0.85 * r + 0.10 * np.maximum(down, 0.0) + 0.04)) ** 2) * ease(0.3 * r, 1.3 * r, down) * np.exp(-np.maximum(down, 0.0) / (7.0 * r + 0.8))
        fades = ease(1.0, 0.75, np.hypot(px, py) / long)
        out["rise"][at] += rise * fades
        out["rough"][at] = np.maximum(out["rough"][at], trail * min(speed / 0.9, 1.6) * fades)
        dead = np.exp(-(side / (0.72 * r)) ** 4) * ease(0.2 * r, 0.9 * r, down) * ease(2.6 * r, 1.5 * r, down)
        out["calm"][at] = np.minimum(out["calm"][at], 1.0 - 0.75 * dead)
        # White where the water falls off the shoulders and where it meets again, when it is fast enough to take in air.
        hard = ease(0.75, 1.9, speed) * min(1.0, 0.35 + r / 0.35)
        flecks = 0.55 + 0.9 * noise2(down / (0.5 * r + 0.1) - 1.6 * speed / (0.5 * r + 0.1) * time * 0.5, side / (0.35 * r + 0.07) + one.number, seed + 5812)
        white = np.maximum.reduce([1.10 * meet, 0.80 * trail * np.exp(-np.maximum(down, 0.0) / (2.6 * r + 0.2)), 0.42 * np.exp(-gap / (0.20 * r + 0.04)) * ease(0.8, 0.0, np.abs(facing + 0.15))])
        out["foam"][at] = np.maximum(out["foam"][at], np.clip(white * hard * np.clip(flecks, 0.1, 1.4), 0.0, 1.0) * fades)
    return out
