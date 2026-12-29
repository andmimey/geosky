"""The ``"water"`` part of a spec: where the drops it asks for go in the scene that was built.

``trace`` takes plain arrays, so it runs without Blender; the builder hands them over and writes the answer into the report.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .land import drop_on_land
from .mesh import drop_on_rock
from .path import STATES, Path, along
from .tree import drop_on_tree
from .view import View

MOST = 200             # points of one way in the report


def thin(way: Path, most: int = MOST) -> Path:
    """The same way with at most about ``most`` points. The ends and every change of state stay."""
    if len(way) <= most:
        return way
    turns = np.nonzero(np.diff(way.state))[0] + 1
    at = np.interp(np.linspace(0.0, way.along[-1], most), way.along, np.arange(len(way)))
    keep = np.unique(np.concatenate([[0, len(way) - 1], turns, np.rint(at).astype(int)]))
    return Path(way.points[keep], way.time[keep], way.state[keep[:-1]], way.end, dict(way.notes))


def trace(ask: dict, trees: list, rocks: list, sampler=None, river=None) -> Path:
    """The way of one drop.

    ``ask`` is one entry of the spec. ``trees`` are skeletons and ``rocks`` hold ``points`` and ``quads`` of a mesh in the world.
    """
    kind, _, number = str(ask.get("on", "trees.0")).partition(".")
    at = ask.get("at")
    if kind in ("trees", "rocks"):
        things, index = (trees if kind == "trees" else rocks), int(number or 0)
        if not 0 <= index < len(things):
            raise ValueError(f"there is no {kind}.{index} in this scene")
        ground = (lambda x, y: float(np.ravel(sampler.height_at(x, y))[0])) if sampler is not None else 0.0
        if kind == "trees":
            return drop_on_tree(things[index], start=at, ground=ground if sampler is not None else None)
        stone = things[index]
        if at is None:
            at = stone.points[int(np.argmax(stone.points[:, 2]))]
        return drop_on_rock(SimpleNamespace(points=stone.points, quads=stone.quads, cavity=np.zeros(len(stone.points))), at,
                            ground=ground(at[0], at[1]) if sampler is not None else 0.0)
    if kind in ("terrain", "island"):
        if sampler is None:
            raise ValueError(f"there is no {kind} in this scene")
        if at is None:
            raise ValueError('a drop on land needs "at": [x, y]')
        x, y = float(at[0]), float(at[1])
        reach = 400.0 if kind == "terrain" else 15.0
        if river is not None:
            # far enough to take in the river, wherever down the valley the slope leads
            reach = max(reach, 2.0 * float(np.hypot(river.course.x - x, river.course.y - y).min()) + 200.0)
        return drop_on_land(sampler, (x, y), river=river, reach=float(ask.get("reach", reach)), ride=float(ask.get("ride", 0.0)))
    raise ValueError(f'"on" is {ask.get("on")!r}; it can be trees.0, rocks.0 (or another number), terrain or island')


def describe(ask: dict, way: Path, views: dict[str, View]) -> dict:
    """What the report says of a drop: its way in the world and in each camera's picture, and where it is at its ``time``."""
    way = thin(way)
    pictures = {name: view.picture(way.points) for name, view in views.items()}

    def shares(rows):
        """Places in the picture; None for what lies behind the camera."""
        return [[round(float(u), 4), round(float(v), 4)] if depth > 0.0 else None for u, v, depth in rows]

    out = {"on": ask.get("on", "trees.0"), **way.as_dict(), "length_m": round(float(along(way.points)[-1]), 2),
           "cameras": {name: shares(rows) for name, rows in pictures.items()}}
    if ask.get("time") is not None:
        now = way.when(float(ask["time"]))
        stretch = int(np.clip(np.searchsorted(way.time, float(ask["time"]), side="right") - 1, 0, len(way.state) - 1))
        out["now"] = {"time": float(ask["time"]), "point": [round(float(v), 3) for v in now],
                      "state": STATES[way.state[stretch]] if ask["time"] < way.time[-1] else way.end,
                      "cameras": {name: shares(view.picture(now))[0] for name, view in views.items()}}
    return out
