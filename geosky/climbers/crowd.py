"""How much is already growing at a place: a grid of small cells, for spacing shoots and leaves. NumPy only."""

from __future__ import annotations

import numpy as np

SLOTS = 1 << 22
#: the cells around the one a thing is in, with the share of it that each feels
AROUND = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int64)
SHARE = np.exp(-0.9 * (AROUND ** 2).sum(axis=1)).astype(np.float32)


class Crowd:
    """Counts of things by place, in cells of ``cell`` meters. The cells are kept in a table of fixed size under a number made
    from their position, so the space needs no bounds; two far cells share a slot once in a long while, which does no harm."""

    def __init__(self, cell: float):
        self.cell = float(cell)
        self.table = np.zeros(SLOTS, np.float32)

    def clear(self) -> None:
        self.table[:] = 0.0

    @staticmethod
    def _slot(at: np.ndarray) -> np.ndarray:
        h = at[..., 0] * 73_856_093 ^ at[..., 1] * 19_349_663 ^ at[..., 2] * 83_492_791
        return (h ^ (h >> 17)) & (SLOTS - 1)

    def add(self, points: np.ndarray, weight=1.0) -> None:
        if not len(points):
            return
        at = np.floor(points / self.cell).astype(np.int64)
        slots = self._slot(at[:, None] + AROUND[None])
        amount = np.broadcast_to(np.asarray(weight, np.float32), (len(points),))[:, None] * SHARE[None]
        if len(points) > 20_000:
            self.table += np.bincount(slots.ravel(), amount.ravel(), SLOTS).astype(np.float32)
        else:
            np.add.at(self.table, slots.ravel(), amount.ravel())

    def at(self, points: np.ndarray) -> np.ndarray:
        return self.table[self._slot(np.floor(points / self.cell).astype(np.int64))]
