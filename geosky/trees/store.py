"""Growable struct-of-arrays storage for tree nodes and buds."""

from __future__ import annotations

import numpy as np

from .. import native


class Store:
    """A set of equally long numpy arrays that grow together.

    ``fields`` maps a name to ``(dtype, trailing_shape, fill_value)``. Rows are appended with
    :meth:`add` and removed with :meth:`compact`; attribute access returns the live part of
    each array as a view.
    """

    def __init__(self, fields: dict, capacity: int = 256):
        object.__setattr__(self, "_fields", dict(fields))
        object.__setattr__(self, "_n", 0)
        object.__setattr__(self, "_cap", capacity)
        data = {}
        for name, (dtype, tail, fill) in fields.items():
            arr = np.empty((capacity, *tail), dtype=dtype)
            arr[...] = fill
            data[name] = arr
        object.__setattr__(self, "_data", data)

    def __len__(self) -> int:
        return self._n

    def __getattr__(self, name):
        data = object.__getattribute__(self, "_data")
        if name in data:
            return data[name][: object.__getattribute__(self, "_n")]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self._data:
            self._data[name][: self._n] = value
        else:
            object.__setattr__(self, name, value)

    def _reserve(self, extra: int) -> None:
        need = self._n + extra
        if need <= self._cap:
            return
        cap = max(need, self._cap * 2)
        for name, (dtype, tail, fill) in self._fields.items():
            arr = np.empty((cap, *tail), dtype=dtype)
            arr[: self._n] = self._data[name][: self._n]
            arr[self._n:] = fill
            self._data[name] = arr
        self._cap = cap

    def add(self, count: int, **values) -> np.ndarray:
        """Append ``count`` rows; unspecified fields take their fill value. Returns the new indices."""
        self._reserve(count)
        start = self._n
        for name, val in values.items():
            self._data[name][start:start + count] = val
        self._n = start + count
        return np.arange(start, start + count)

    def compact(self, keep: np.ndarray) -> np.ndarray:
        """Keep the rows where ``keep`` is true. Returns the old-to-new index map (-1 if removed)."""
        keep = np.asarray(keep, dtype=bool)
        n_new = int(keep.sum())
        remap = np.full(self._n, -1, dtype=np.int64)
        remap[keep] = np.arange(n_new)
        if native.core and self._n:
            native.core.compact([arr[: self._n].reshape(self._n, -1).view(np.uint8) for arr in self._data.values()], keep)
        for name, (dtype, tail, fill) in self._fields.items():
            arr = self._data[name]
            if not native.core:
                arr[:n_new] = arr[: self._n][keep]
            arr[n_new: self._n] = fill
        self._n = n_new
        return remap

    def snapshot(self) -> dict:
        """Copies of every live array."""
        return {name: self._data[name][: self._n].copy() for name in self._fields}
