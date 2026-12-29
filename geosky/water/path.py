"""The way of one drop, as every tracer of this package returns it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: What a drop is doing on one stretch of its way.
ON, FALLING, INSIDE, AFLOAT = range(4)
STATES = ("on", "falling", "inside", "afloat")


@dataclass
class Path:
    """Points a drop passes, when it passes them, and what it does from each point to the next.

    ``points`` is (n, 3) in meters. ``time`` is in seconds from the start and never runs back. ``state``
    has one entry for each stretch, so it is one shorter than ``points``: ``ON`` a surface, ``FALLING``
    through the air, ``INSIDE`` a crack, or ``AFLOAT`` on a river. ``end`` says in a word why the way ends.
    """

    points: np.ndarray
    time: np.ndarray
    state: np.ndarray
    end: str = ""
    notes: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def along(self) -> np.ndarray:
        """Distance run at each point, in meters."""
        return along(self.points)

    def at(self, distance) -> np.ndarray:
        """Places on the way after ``distance`` meters (a number or an array)."""
        run = self.along
        return np.stack([np.interp(distance, run, self.points[:, k]) for k in range(3)], axis=-1)

    def when(self, seconds) -> np.ndarray:
        """Places on the way at a time or times."""
        return np.stack([np.interp(seconds, self.time, self.points[:, k]) for k in range(3)], axis=-1)

    def upto(self, stop: int) -> "Path":
        """The way as far as point ``stop``."""
        return Path(self.points[:stop + 1], self.time[:stop + 1], self.state[:stop], self.end, dict(self.notes))

    def then(self, other: "Path") -> "Path":
        """This way and then ``other``, which starts where this one ends."""
        return Path(np.concatenate([self.points, other.points[1:]]),
                    np.concatenate([self.time, other.time[1:] - other.time[0] + self.time[-1]]),
                    np.concatenate([self.state, other.state]), other.end, {**self.notes, **other.notes})

    def as_dict(self, decimals: int = 3) -> dict:
        """Plain lists, for a report."""
        return {"points": np.round(self.points, decimals).tolist(), "seconds": np.round(self.time, 2).tolist(),
                "state": [STATES[k] for k in self.state], "end": self.end}


def along(points: np.ndarray) -> np.ndarray:
    """Running length of a line of points (n, d)."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def even(points: np.ndarray, step: float) -> np.ndarray:
    """The same line with points about ``step`` apart. Both ends stay."""
    run = along(points)
    if run[-1] <= 0.0:
        return points[:1].copy()
    at = np.linspace(0.0, run[-1], max(2, int(np.ceil(run[-1] / step)) + 1))
    return np.stack([np.interp(at, run, points[:, k]) for k in range(points.shape[1])], axis=1)


def smooth(points: np.ndarray, reach: float) -> np.ndarray:
    """Even a line out over about ``reach`` (in the units of the points). Both ends stay."""
    run = along(points)
    if len(points) < 3 or reach <= 0.0:
        return points.copy()
    out = points.astype(np.float64).copy()
    for k in range(1, len(points) - 1):
        # near an end the window shrinks, so that the ends stay where they are
        room = min(reach, run[k] - run[0], run[-1] - run[k])
        a, b = np.searchsorted(run, [run[k] - room, run[k] + room], side="left")
        b = min(b + 1, len(points))
        weight = 1.0 - np.abs(run[a:b] - run[k]) / max(room, 1e-12)
        weight = np.maximum(weight, 0.0)
        if weight.sum() > 0.0:
            out[k] = weight @ points[a:b] / weight.sum()
    return out
