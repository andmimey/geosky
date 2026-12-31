"""Vectorized traversals of a tree stored as a parent array.

Nodes are always stored so that a parent's index is lower than its children's. Sums toward
the root run level by level; sums away from the root use pointer doubling, which needs only
about log2(depth) passes.
"""

from __future__ import annotations

import numpy as np

from .. import native


def path_sum(parent: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For every node, the sum of ``values`` over the node and all its ancestors."""
    if native.core and values.ndim < 3:
        return native.core.path_sum(parent, np.asarray(values, np.float64))
    n = len(parent)
    anc = np.empty(n + 1, dtype=np.int64)
    anc[:n] = np.where(parent < 0, n, parent)
    anc[n] = n
    acc = np.zeros((n + 1, *values.shape[1:]), dtype=np.float64)
    acc[:n] = values
    while not np.all(anc[:n] == n):
        acc = acc + acc[anc]
        anc = anc[anc]
    return acc[:n]


def unit_hash(uid: np.ndarray, salt: int = 0) -> np.ndarray:
    """A random number from 0 to 1 for each id, the same from run to run. Use it for anything a node
    should keep when the arrays around it are reordered: its bark, the day its leaves fall."""
    h = (np.asarray(uid).astype(np.uint64) + np.uint64(salt % (1 << 62))) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def draw_in(parent: np.ndarray, pos: np.ndarray, radius: np.ndarray, left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Places and radii of the nodes once every branch has shrunk to the share ``left`` of its size, toward the place where it
    grows from the rest of the tree. ``left`` is 1 for wood that stays as it is and one number for all of a branch that shrinks."""
    shrinks = (left < 1.0) & (parent >= 0)
    from_foot = path_sum(parent, np.where(shrinks[:, None], pos - pos[np.maximum(parent, 0)], 0.0))
    return pos - (1.0 - left)[:, None] * from_foot, radius * left


class Topology:
    """Derived structure of a node tree for one moment in time.

    ``parent`` is the parent index (-1 at a root) and ``main`` the index of the child that
    continues a node's axis (-1 if none). An axis is a chain of main children; its first node
    is the axis head.
    """

    def __init__(self, parent: np.ndarray, main: np.ndarray):
        n = len(parent)
        self.n = n
        self.parent = parent
        self.main = main
        made = native.core.topology(parent, main) if native.core else None
        #: where the children of each node begin in ``children``; only with the compiled core
        self.first = self.children = None
        if made:
            (self.depth, self.is_main, self.is_head, self.order, self.head, self.index, self.child_count,
             self.first, self.children) = made
            return
        self.depth = np.rint(path_sum(parent, np.ones(n))).astype(np.int64) - 1
        order = np.argsort(self.depth, kind="stable")
        counts = np.bincount(self.depth, minlength=1)
        self.levels = np.split(order, np.cumsum(counts)[:-1])
        has_parent = parent >= 0
        safe_parent = np.where(has_parent, parent, 0)
        #: true where a node continues its parent's axis
        self.is_main = has_parent & (main[safe_parent] == np.arange(n))
        #: true at the first node of every lateral axis (not the root)
        self.is_head = has_parent & ~self.is_main
        self.order = np.rint(path_sum(parent, self.is_head.astype(np.float64))).astype(np.int64)
        jump = np.where(self.is_main, parent, np.arange(n))
        while True:
            nxt = jump[jump]
            if np.array_equal(nxt, jump):
                break
            jump = nxt
        #: index of the first node of the axis each node belongs to
        self.head = jump
        #: position of each node along its axis (0 at the head)
        self.index = self.depth - self.depth[self.head]
        self.child_count = np.bincount(parent[has_parent], minlength=n)

    def subtree_sum(self, values: np.ndarray) -> np.ndarray:
        """For every node, the sum of ``values`` over the node and all its descendants."""
        if self.first is not None and native.core:
            values = np.asarray(values, np.float64)
            if values.ndim > 1:
                return np.stack([self.subtree_sum(column) for column in np.moveaxis(values, -1, 0)], axis=-1)
            return native.core.subtree_sum(self.first, self.children, values)
        acc = np.array(values, dtype=np.float64, copy=True)
        parent = self.parent
        for lvl in range(len(self.levels) - 1, 0, -1):
            idx = self.levels[lvl]
            np.add.at(acc, parent[idx], acc[idx])
        return acc

    def descendants_of(self, flags: np.ndarray) -> np.ndarray:
        """True for flagged nodes and everything that grows from them."""
        if self.first is not None and native.core:
            return native.core.descendants(self.parent, flags)
        return path_sum(self.parent, flags.astype(np.float64)) > 0.5

    def choose_main(self, score: np.ndarray, eligible: np.ndarray) -> np.ndarray:
        """Pick, for every node, the eligible child with the highest score (-1 if none)."""
        if native.core:
            return native.core.choose_main(self.parent, score, eligible)
        n = self.n
        idx = np.nonzero(eligible & (self.parent >= 0))[0]
        main = np.full(n, -1, dtype=np.int64)
        if len(idx) == 0:
            return main
        par = self.parent[idx]
        order = np.lexsort((score[idx], par))
        par_sorted = par[order]
        last = np.nonzero(np.r_[par_sorted[1:] != par_sorted[:-1], True])[0]
        main[par_sorted[last]] = idx[order][last]
        return main
