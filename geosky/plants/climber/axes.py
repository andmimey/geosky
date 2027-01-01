"""Sums and maxima over everything that grows beyond a node, for a plant kept as shoots. NumPy only."""

from __future__ import annotations

import numpy as np

#: larger than any time or sum that is compared
FAR = 1e5


class Shoots:
    """The nodes of a plant ordered shoot by shoot. ``shoot`` and ``index`` say where in which shoot a node is; the ``parent`` of
    a shoot's first node is on the shoot it grew from, which is always an older one with a lower ``order``."""

    def __init__(self, parent: np.ndarray, shoot: np.ndarray, index: np.ndarray, order: np.ndarray):
        self.count = len(parent)
        if not self.count:
            self.levels = []
            return
        rows = np.lexsort((-index.astype(np.int64), shoot))                # from the tip of each shoot to its foot
        self.levels = []
        for level in range(int(order.max()), -1, -1):
            at = rows[order[rows] == level]
            if not len(at):
                continue
            last = np.append(shoot[at][1:] != shoot[at][:-1], True)
            segment = np.cumsum(last) - last
            self.levels.append((at, segment, np.append(0, np.nonzero(last)[0][:-1] + 1), at[last], parent[at[last]]))

    def highest(self, values: np.ndarray) -> np.ndarray:
        """For every node the largest of the values at it and beyond it."""
        out = np.array(values, np.float64)
        for at, segment, _, foot, parent in self.levels:
            out[at] = np.maximum.accumulate(out[at] + segment * FAR) - segment * FAR
            on = parent >= 0
            np.maximum.at(out, parent[on], out[foot[on]])
        return out

    def total(self, values: np.ndarray) -> np.ndarray:
        """For every node the sum of the values at it and beyond it."""
        out = np.array(values, np.float64)
        for at, segment, first, foot, parent in self.levels:
            run = np.cumsum(out[at])
            out[at] = run - np.append(0.0, run[first[1:] - 1])[segment]
            on = parent >= 0
            np.add.at(out, parent[on], out[foot[on]])
        return out
