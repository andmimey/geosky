"""Areoles and their spines: the small felted pads on a cactus and the needles that stand on them. Pure NumPy.

A cluster is one areole with its spines, drawn a few times over with different chances and then repeated at every areole
of the plant. Its x runs along the stem toward the tip, y across it and z straight out. From far off a needle is thinner than a pixel
and would only make grain, so each cluster also comes in thinner sets (:data:`LEVELS`): fewer spines, each drawn wider, so
that the plant keeps the same veil of spines. Past the last set the stem's color takes over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parts import Surface, chance, sheet_faces, unit

#: share of the spines that a set keeps, and how much wider it draws them
LEVELS = ((1.0, 1.0), (0.5, 1.7), (0.27, 3.0), (0.14, 5.4))
VARIANTS = 7


@dataclass(frozen=True)
class Needles:
    """One kind of areole."""

    radials: int = 14            # thin spines that lie flat around the rim
    radial_length: float = 0.018
    radial_spread: float = 74.0  # degrees away from straight out
    centrals: int = 4            # stout ones that stand out
    central_length: float = 0.05
    central_spread: float = 38.0
    width: float = 0.0011        # of a central spine at its base; radial spines are thinner
    radial_width: float = 0.55   # of a radial spine, against a central one
    down: float = 0.5            # 0 centrals point any way, 1 all of them down
    curve: float = 0.15          # how far a spine bends toward the foot of the plant by its tip
    hook: float = 0.0            # the tip of the longest central turned back like a fish hook
    felt: float = 0.004          # radius of the felted pad


def _needles(base, heading, length, width, curve, hook, rows: int, sides: int, pick) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tapering needles from ``base`` along ``heading``, bent toward -x."""
    n = len(length)
    t = np.linspace(0.0, 1.0, rows)
    bend = np.array([-1.0, 0.0, 0.0])
    side = np.cross(heading, bend)
    side = np.where(np.linalg.norm(side, axis=1, keepdims=True) < 1e-3, [0.0, 1.0, 0.0], side)
    side = unit(side)
    other = np.cross(side, heading)      # toward the bend
    turn = np.sign((other * bend).sum(1, keepdims=True) + 1e-9)
    other = other * turn
    sag = curve[:, None] * t ** 2 + hook[:, None] * np.clip((t - 0.78) / 0.22, 0.0, 1.0) ** 1.5 * 0.42
    reach = t[None] - hook[:, None] * np.clip((t - 0.85) / 0.15, 0.0, 1.0) ** 2 * 0.16
    middle = base[:, None] + length[:, None, None] * (reach[..., None] * heading[:, None] + sag[..., None] * other[:, None])
    thick = 0.5 * width[:, None] * (1.0 - 0.94 * t ** 1.4)
    thick[:, 0] *= 1.25
    a = 2.0 * np.pi * np.arange(sides) / sides
    ring = np.cos(a)[None, None, :, None] * side[:, None, None] + np.sin(a)[None, None, :, None] * other[:, None, None]
    points = middle[:, :, None] + thick[..., None, None] * ring
    faces = sheet_faces(rows, sides, n, closed=True)
    along = np.broadcast_to(t[None, :, None], (n, rows, sides))
    rand = np.broadcast_to(pick[:, None, None], (n, rows, sides))
    return points.reshape(-1, 3), faces, {"gs_along": along.reshape(-1), "gs_pick": rand.reshape(-1), "gs_felt": np.zeros(n * rows * sides)}


def _felt(radius: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """The areole itself: a low oval cushion."""
    rows, sides = 4, 8
    t = np.linspace(0.0, 1.0, rows) * np.pi / 2
    a = 2.0 * np.pi * np.arange(sides) / sides
    r, z = np.cos(t) * radius, np.sin(t) * radius * 0.55
    points = np.stack([1.3 * r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.broadcast_to(z[:, None], (rows, sides))], -1)
    n = rows * sides
    return points.reshape(-1, 3), sheet_faces(rows, sides, closed=True), {"gs_along": np.zeros(n), "gs_pick": np.full(n, 0.5), "gs_felt": np.ones(n)}


def cluster(kind: Needles, variant: int, level: int, salt: int = 0) -> Surface:
    """One areole. ``level`` is the row of :data:`LEVELS` to draw it by."""
    keep, widen = LEVELS[level]
    n, m = int(kind.radials), int(kind.centrals)
    ids = np.arange(n + m) + 1000 * variant
    c = lambda k: chance(ids, 40 + k, salt)
    radial = np.arange(n + m) < n
    around = np.where(radial, (np.arange(n + m) + 0.7 * (c(0) - 0.5)) * 2.0 * np.pi / max(n, 1),
                      np.pi * (1.0 + (2.0 * c(0) - 1.0) * (1.0 - 0.75 * kind.down)) + (np.arange(n + m) - n) * 2.4 * (1.0 - kind.down))
    away = np.radians(np.where(radial, kind.radial_spread + 20.0 * (c(1) - 0.5), kind.central_spread * (0.35 + 1.1 * c(1))))
    heading = np.stack([np.sin(away) * np.cos(around), np.sin(away) * np.sin(around), np.cos(away)], -1)
    length = np.where(radial, kind.radial_length, kind.central_length) * (0.62 + 0.62 * c(2))
    if m:
        length[n] = 1.15 * kind.central_length
    width = kind.width * np.where(radial, kind.radial_width, 1.0) * (0.8 + 0.4 * c(3)) * widen
    hook = np.where(np.arange(n + m) == n, kind.hook, 0.0)
    curve = kind.curve * (0.4 + 1.2 * c(4))
    # the centrals are what the eye knows the plant by, so they go last
    order = np.argsort(np.where(radial, 1.0, 0.0) + 0.99 * c(5), kind="stable")
    kept = order[: max(1, int(round(keep * (n + m))))]
    base = heading * [1.2, 0.9, 0.0] * kind.felt * 0.7
    rows, sides = (5, 5) if level == 0 else (3, 3)
    made = [_needles(base[kept], heading[kept], length[kept], width[kept], curve[kept], hook[kept], rows, sides, c(6)[kept])]
    if level < 2 and kind.felt > 0.0:
        made.append(_felt(kind.felt))
    first = np.r_[0, np.cumsum([len(p) for p, _, _ in made])]
    return Surface.of(f"areole_{variant}_{level}", "spine", np.concatenate([p for p, _, _ in made]),
                      np.concatenate([f + a for (_, f, _), a in zip(made, first)]), {k: np.concatenate([d[k] for _, _, d in made]) for k in made[0][2]})


def level_of(grain: np.ndarray, width: float, ids: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Which set to draw each areole by, and whether it is drawn at all, from the width of a pixel there. Neighbors change over one by
    one and not all at once, so no edge shows on the plant and a camera that comes closer sees no jump."""
    want = np.log(np.maximum(0.62 * grain / max(width, 1e-5), 1e-3)) / np.log(1.75)
    level = np.clip(np.round(want + chance(ids, 71, seed) - 0.5), 0, len(LEVELS) - 1).astype(np.int64)
    return level, chance(ids, 72, seed) > (want - 3.6) / 1.4


def veil(grain: np.ndarray, width: float) -> np.ndarray:
    """Share of the spines that are not drawn at a place and that its color has to stand in for, 0 to 1."""
    want = np.log(np.maximum(0.62 * np.asarray(grain) / max(width, 1e-5), 1e-3)) / np.log(1.75)
    return np.clip((want - 3.6) / 1.4, 0.0, 1.0)


def shapes_of(kinds: list[Needles], salt: int = 0) -> list[Surface]:
    """Every cluster of the given kinds: kind by kind, set by set, variant by variant (see :func:`index`)."""
    return [cluster(kind, v + 100 * k, lvl, salt) for k, kind in enumerate(kinds) for lvl in range(len(LEVELS)) for v in range(VARIANTS)]


def index(kind: np.ndarray, level: np.ndarray, ids: np.ndarray, seed: int) -> np.ndarray:
    """Place in the list of :func:`shapes_of` of the cluster each areole shows."""
    return (np.asarray(kind) * len(LEVELS) + level) * VARIANTS + np.minimum((chance(ids, 73, seed) * VARIANTS).astype(np.int64), VARIANTS - 1)
