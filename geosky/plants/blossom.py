"""Flowers and fruit of cacti, each at any moment between bud and withered husk. Pure NumPy.

A flower is a green tube with rings of petals and a brush of stamens; its fruit is the foot of that tube, swollen. Nothing
is swapped for something else on the way: a bud is the same flower closed, and it opens by its petals leaning out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trees.leaf_twigs import hex_rgb
from .forms import ramp
from .parts import Surface, sheet_faces

DAYS = 365.0


@dataclass(frozen=True)
class Bloom:
    """One kind of flower and what comes of it. Lengths in meters, colors as hex."""

    width: float = 0.09          # across the open flower
    tube: float = 0.06           # length of the green tube below the petals
    swollen: float = 0.13        # radius of the tube at its foot, where the fruit will be, against the flower's width
    petals: int = 24
    petal_width: float = 0.42    # share of the petal's length
    color: str = "#f4f1e2"
    tip: str = "#f4f1e2"         # toward the end of a petal
    outer: str = "#8d9a5c"       # the outermost, scale-like petals
    stamens: int = 90
    stamen_color: str = "#e8cf74"
    days: float = 2.0            # that it stays open
    fruit_length: float = 0.07
    fruit_width: float = 0.045
    fruit_color: str = "#7d8a45"
    ripe_color: str = "#a4483a"
    pulp: str = "#b3121c"
    splits: bool = False         # the ripe fruit bursts and curls back from its pulp
    fruit_days: float = 60.0     # from the flower to when the fruit is gone
    fruit_set: float = 0.6       # share of flowers that make a fruit


def stage(day: float, kind: Bloom, sets_fruit: bool) -> dict:
    """What a flower that opens on day 0 looks like on ``day``."""
    over = kind.days
    last = over + kind.fruit_days
    return {
        "size": float(ramp(day, -32.0, -2.0)),
        "open": float(ramp(day, -0.3, 0.6) * (1.0 - 0.85 * ramp(day, over, over + 1.2))),
        "wilt": float(ramp(day, over, over + 3.0)),
        "left": float(1.0 - ramp(day, over + 2.5, over + 12.0)),
        "fruit": float(ramp(day, over + 1.0, over + 0.5 * kind.fruit_days)) if sets_fruit else 0.0,
        "ripe": float(ramp(day, over + 0.42 * kind.fruit_days, over + 0.72 * kind.fruit_days)),
        "split": float(ramp(day, over + 0.70 * kind.fruit_days, over + 0.80 * kind.fruit_days)) if kind.splits else 0.0,
        "gone": float(ramp(day, last - 0.12 * kind.fruit_days, last)),
    }


def alive(day: float, kind: Bloom) -> bool:
    return -32.0 < day < kind.days + kind.fruit_days


class _Pile:
    """Collects the pieces of one flower."""

    def __init__(self):
        self.points, self.faces, self.color, self.soft, self.count = [], [], [], [], 0

    def add(self, points, faces, color, soft) -> None:
        points = np.asarray(points, float).reshape(-1, 3)
        n = len(points)
        self.points.append(points)
        self.faces.append(np.asarray(faces).reshape(-1, 4) + self.count)
        self.color.append(np.broadcast_to(np.asarray(color, float), (n, 3)) if np.ndim(color) == 1 else np.asarray(color, float).reshape(n, 3))
        self.soft.append(np.broadcast_to(np.asarray(soft, float), (n,)))
        self.count += n

    def surface(self, name: str) -> Surface | None:
        if not self.points:
            return None
        return Surface.of(name, "petal", np.concatenate(self.points), np.concatenate(self.faces),
                          {"gs_color": np.concatenate(self.color), "gs_soft": np.concatenate(self.soft)})


def revolve(z: np.ndarray, r: np.ndarray, sides: int, lobes: int = 0, depth: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    a = 2.0 * np.pi * np.arange(sides) / sides
    rr = np.asarray(r)[:, None] * (1.0 - depth * (0.5 - 0.5 * np.cos(lobes * a))[None])
    points = np.stack([rr * np.cos(a), rr * np.sin(a), np.broadcast_to(np.asarray(z)[:, None], rr.shape)], -1)
    return points, sheet_faces(len(z), sides, closed=True)


def _petals(pile: _Pile, rng, count: int, root: float, height: float, length: float, width: float, lean: float, curl: float,
            color, tip, soft: float, rows: int, cols: int, turn: float, cup: float = 0.35, blunt: float = 0.6, wither: float = 0.0,
            around: float = 1.0, thick: float = 0.0) -> None:
    """A ring of petals that leave the axis at ``lean`` radians and bend out by ``curl`` more toward their tips."""
    if count < 1 or length <= 1e-5:
        return
    s = np.linspace(0.0, 1.0, rows)
    v = np.linspace(-1.0, 1.0, cols)
    j = rng.normal(0.0, 1.0, (4, count))
    ln = length * (1.0 + 0.07 * j[0])
    angle = lean + 0.09 * j[1][:, None] + (curl + 0.10 * j[2][:, None]) * s[None] ** 1.3
    angle = angle + wither * (0.8 + 0.5 * j[3][:, None]) * s[None] ** 2 * 1.1
    mid = 0.5 * (angle[:, 1:] + angle[:, :-1])
    ds = np.diff(s)[None] * ln[:, None]
    out = root + np.concatenate([np.zeros((count, 1)), np.cumsum(np.sin(mid) * ds, 1)], 1)
    up = height + np.concatenate([np.zeros((count, 1)), np.cumsum(np.cos(mid) * ds, 1)], 1)
    outline = np.clip(s / 0.62, 0.0, 1.0) ** 0.55 * (1.0 - np.clip((s - 0.62) / 0.38, 0.0, 1.0) ** (1.0 + 2.0 * blunt)) ** 0.55
    outline = np.maximum(outline, 0.18 * (1.0 - s))
    half = 0.5 * width * outline * (1.0 - 0.55 * wither)
    lift = -cup * half[None, :, None] * (v ** 2)[None, None] * np.ones((count, 1, 1))
    side = np.broadcast_to(half[None, :, None] * v[None, None], lift.shape)
    x = out[:, :, None] + np.cos(angle)[:, :, None] * lift
    z = up[:, :, None] - np.sin(angle)[:, :, None] * lift
    az = turn + around * 2.0 * np.pi * (np.arange(count) + 0.12 * j[0]) / count
    ca, sa = np.cos(az)[:, None, None], np.sin(az)[:, None, None]
    points = np.stack([x * ca - side * sa, x * sa + side * ca, z], -1)
    blend = (s[None, :, None, None] ** 1.5)
    rgb = np.asarray(color) * (1.0 - blend) + np.asarray(tip) * blend
    rgb = np.broadcast_to(rgb, (count, rows, cols, 3)) * (1.0 + 0.05 * j[1][:, None, None, None])
    pile.add(points, sheet_faces(rows, cols, count), rgb.reshape(-1, 3), soft)


def _dot(now: dict, kind: Bloom, size: float, scale: float) -> Surface | None:
    """A flower or fruit from far off: a few triangles of about its size and color."""
    pile = _Pile()
    if now["left"] > 0.5:
        half, tube = 0.5 * kind.width * size, kind.tube * size
        z = np.array([0.0, tube, tube + half * (1.0 - 0.6 * now["open"]), tube + 0.3 * half])
        points, faces = revolve(z, half * np.array([0.3, 0.45, 0.4 + 0.5 * now["open"], 0.02]), 5)
        tone = np.array(hex_rgb(kind.color)) * (1.0 - now["wilt"]) + np.array(hex_rgb("#6b5236")) * now["wilt"]
        green = np.array(hex_rgb(kind.outer))
        pile.add(points, faces, np.repeat(np.stack([green, green, tone, tone]), 5, axis=0), 0.2)
    elif now["fruit"] > 0.0:
        grown = now["fruit"] * (1.0 - now["gone"])
        long, wide = kind.fruit_length * scale * grown, 0.5 * kind.fruit_width * scale * grown
        tone = np.array(hex_rgb(kind.fruit_color)) * (1.0 - now["ripe"]) + np.array(hex_rgb(kind.ripe_color)) * now["ripe"]
        points, faces = revolve(np.array([0.0, 0.5, 1.0]) * long, wide * np.array([0.5, 1.0, 0.1]), 5)
        pile.add(points, faces, tone, 0.1)
    return pile.surface("flower")


def flower(day: float, kind: Bloom, scale: float, seed: int, fine: float = 1.0, sets_fruit: bool = True) -> Surface | None:
    """The flower or fruit on ``day``, with its foot at the origin and its axis along z. ``fine`` from 0 to 1 sets how much of it
    is drawn: 1 for a camera beside it, 0 from ten steps away,
    -1 for a dot of the right color."""
    if not alive(day, kind):
        return None
    now = stage(day, kind, sets_fruit)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 60013])
    size = scale * now["size"] * (0.9 + 0.2 * rng.random())
    if size < 1e-3:
        return None
    if fine < -0.7:                      # about three pixels wide
        return _dot(now, kind, size, scale)
    pile = _Pile()
    brown = np.array(hex_rgb("#6b5236"))
    fade = lambda hexed, amount: np.array(hex_rgb(hexed)) * (1.0 - amount) + brown * amount
    wilt, left = now["wilt"], now["left"]
    rows, cols, sides = (7, 5, 14) if fine > 0.6 else (4, 3, 8) if fine > 0.2 else (3, 2, 6)
    many = 1.0 if fine > 0.2 else 0.5
    throat = 0.17 * kind.width * size
    foot = kind.swollen * kind.width * size
    tube = kind.tube * size
    keep = left if now["fruit"] > 0.0 else left * (1.0 - ramp(day, kind.days + 3.0, kind.days + 11.0))
    if keep > 0.01:
        # scales run up the tube and pass into the outer petals
        z = np.array([0.0, 0.12, 0.35, 0.7, 1.0]) * tube * (0.35 + 0.65 * keep)
        r = np.array([0.62, 0.95, 1.0, 0.92, 1.05]) * np.array([0.9 * foot, foot, foot, 0.5 * (foot + throat), throat]) * (0.3 + 0.7 * keep)
        points, faces = revolve(z, r, sides)
        green = fade(kind.outer, 0.6 * wilt)
        pile.add(points, faces, green, 0.05)
        half = 0.5 * kind.width * size * keep
        length = half * 1.02
        opened = now["open"]
        lean = np.radians(-9.0 + 55.0 * opened)
        curl = np.radians(2.0 + 40.0 * opened)
        top = float(z[-1])
        if fine > 0.2:
            for k, (at, share) in enumerate(((0.25, 0.30), (0.5, 0.36), (0.75, 0.45))):
                _petals(pile, rng, 7, float(np.interp(at, z / max(top, 1e-9), r)) * 0.98, at * top, share * length, 0.30 * length, np.radians(9.0), np.radians(5.0 + 12.0 * opened),
                        green, green * 0.8, 0.15, 3, 3, 0.9 * k, blunt=0.2)
        rings = [(0.30, 0.86, 1.10, "outer"), (0.40, 1.0, 1.0, "mid"), (0.30, 0.92, 0.80, "inner")]
        for k, (share, long, spread, name) in enumerate(rings):
            count = max(4, int(round(kind.petals * share * many)))
            base, tip = (kind.outer, kind.color) if name == "outer" else (kind.color, kind.tip)
            _petals(pile, rng, count, throat * (1.0 - 0.10 * k), top - 0.05 * tube * k, long * length, kind.petal_width * length / many ** 0.7,
                    lean * spread, curl * spread, fade(base, 0.8 * wilt), fade(tip, 0.75 * wilt), 0.45, rows, cols, 1.3 * k, wither=wilt)
        if opened > 0.05 and wilt < 0.7:
            glow = np.array(hex_rgb(kind.stamen_color))
            rise = 0.42 * half * ramp(opened, 0.05, 0.6)
            if fine > 0.45:
                n = int(kind.stamens * (1.0 if fine > 0.75 else 0.5))
                rho = throat * 1.15 * np.sqrt((np.arange(n) + 0.5) / n)
                az = np.arange(n) * 2.39996 + rng.random()
                base = np.stack([0.75 * rho * np.cos(az), 0.75 * rho * np.sin(az), np.full(n, top - 0.25 * tube)], -1)
                end = np.stack([1.55 * rho * np.cos(az), 1.55 * rho * np.sin(az), top + rise * (1.0 - 0.45 * (rho / (1.15 * throat)) ** 2) * rng.uniform(0.85, 1.12, n)], -1)
                thin = 0.0045 * kind.width * size
                a = 2.0 * np.pi * np.arange(3) / 3
                disc = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
                stalk = np.stack([base[:, None] + thin * disc, end[:, None] + thin * disc], 1)
                pile.add(stalk, sheet_faces(2, 3, n, closed=True), glow * [0.9, 1.0, 0.8] + 0.08, 0.3)
                bead = 0.0105 * kind.width * size
                ball = np.stack([end[:, None] + s * bead * disc + [0, 0, h * bead] for s, h in ((0.1, -1.2), (1.0, -0.4), (1.0, 0.5), (0.1, 1.2))], 1)
                pile.add(ball, sheet_faces(4, 3, n, closed=True), glow, 0.1)
            else:
                points, faces = revolve(top + rise * np.array([0.1, 0.55, 0.8]), throat * np.array([1.4, 1.1, 0.02]), max(sides // 2, 5))
                pile.add(points, faces, glow, 0.1)
    if now["fruit"] > 0.0:
        grown = now["fruit"] * (1.0 - now["gone"])
        long, wide = kind.fruit_length * scale * grown, 0.5 * kind.fruit_width * scale * grown
        ripe = np.array(hex_rgb(kind.fruit_color)) * (1.0 - now["ripe"]) + np.array(hex_rgb(kind.ripe_color)) * now["ripe"]
        split = now["split"]
        t = np.linspace(0.0, 1.0, 9 if fine > 0.2 else 5)
        body = np.sin(np.pi * (0.10 + 0.76 * t)) ** 0.65
        body = np.r_[0.45 * body[0], body[1:]]
        if split < 0.02:
            rim = np.r_[body, 0.05 * body[-1]]
            z = np.r_[t, 0.90] * long
            points, faces = revolve(z, rim * wide, sides, lobes=5, depth=0.05)
            pile.add(points, faces, ripe * (1.0 - 0.18 * np.repeat(np.r_[t, 1.0], sides)[:, None]), 0.08)
        else:
            # the rind tears from the top into lobes that curl back and show their red inside
            cut = 0.42
            low = t[t <= cut + 0.05]
            points, faces = revolve(low * long, body[: len(low)] * wide, sides)
            pile.add(points, faces, ripe, 0.08)
            red = np.array(hex_rgb(kind.pulp))
            for inner, tone in ((0.0, ripe), (0.05, red)):
                _petals(pile, np.random.default_rng([seed & 0x7FFFFFFF, 7]), 4, body[len(low) - 1] * wide * (1.0 - inner), float(low[-1]) * long * (1.0 - 0.02 * inner), 0.75 * long, 1.75 * wide,
                        np.radians(-14.0 + 66.0 * split), np.radians(10.0 + 60.0 * split), tone, tone, 0.12, rows, cols, 0.4, cup=0.35)
            points, faces = revolve(np.array([0.30, 0.55, 0.80, 0.92]) * long, wide * np.array([0.9, 0.86, 0.6, 0.02]) * (1.0 - 0.3 * now["gone"]), sides)
            pile.add(points, faces, red, 0.12)
    return pile.surface("flower")
