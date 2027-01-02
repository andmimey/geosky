"""Keeping things apart: which of many candidate places may be taken when each thing needs room around it. Pure numpy."""

from __future__ import annotations

import math

import numpy as np


def keep_apart(places: np.ndarray, room, taken: np.ndarray | None = None, taken_room=None) -> np.ndarray:
    """True for the places that are taken, going through them in order: one is taken if all taken so far leave it room.

    ``places`` is (N, 2) and ``room`` is a width in meters for each, or one for all. Two of them may stand as near to each other
    as half of both widths together. ``taken`` are places taken from the start, with ``taken_room`` (the same as ``room`` where
    not given)."""
    places = np.asarray(places, float).reshape(-1, 2)
    room = np.broadcast_to(np.asarray(room, float), (len(places),))
    before = np.zeros((0, 2)) if taken is None else np.asarray(taken, float).reshape(-1, 2)
    before_room = np.broadcast_to(np.asarray(room.max(initial=0.0) if taken_room is None else taken_room, float), (len(before),))
    cell = max(room.max(initial=0.0), before_room.max(initial=0.0), 1e-6)
    grid: dict = {}

    def put(x, y, r):
        grid.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append((x, y, r))

    for (x, y), r in zip(before, before_room):
        put(x, y, r)
    kept = np.zeros(len(places), bool)
    for i, ((x, y), r) in enumerate(zip(places.tolist(), room.tolist())):
        a, b = math.floor(x / cell), math.floor(y / cell)
        near = (q for u in (a - 1, a, a + 1) for v in (b - 1, b, b + 1) for q in grid.get((u, v), ()))
        if any((x - qx) ** 2 + (y - qy) ** 2 < (0.5 * (r + qr)) ** 2 for qx, qy, qr in near):
            continue
        kept[i] = True
        put(x, y, r)
    return kept
