"""Parts that take the processor long are worked out once and kept in files: clouds, banks of mist, land.

``GEOSKY_CACHE`` names the folder for them, so that one machine can work them out and another, which only draws, can read them.
On the second machine set ``GEOSKY_CACHE_ONLY=1`` as well: a part that is missing from the folder then stops the build
with its name, where it would otherwise be worked out again, for minutes and on all cores.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np


class Missing(RuntimeError):
    """A part is not in the cache of a machine that may not work it out."""


def before_work(what: str) -> None:
    """Call before working out a part that the cache does not hold. Raises :class:`Missing` with ``GEOSKY_CACHE_ONLY``."""
    if os.environ.get("GEOSKY_CACHE_ONLY", "0").strip() not in ("", "0"):
        raise Missing(f"{what} is not in the cache ({os.environ.get('GEOSKY_CACHE') or 'GEOSKY_CACHE is not set'}), and GEOSKY_CACHE_ONLY says not to work it out here. "
                      "Build the same spec without pictures where that is allowed, with the same GEOSKY_CACHE, and bring the folder over")


def folder(kind: str) -> str:
    """The folder for one kind of part, created if needed: in ``GEOSKY_CACHE`` if that is set, otherwise in the system's temp folder."""
    named = os.environ.get("GEOSKY_CACHE")
    base = named or os.path.join(tempfile.gettempdir(), "geosky_cache")
    if not named and os.path.isdir(base) and not os.access(base, os.W_OK):
        base = f"{base}_{os.getuid() if hasattr(os, 'getuid') else os.getpid()}"          # it belongs to somebody else on this machine
    path = os.path.join(base, kind)
    os.makedirs(path, exist_ok=True)
    return path


def save(path: str, arrays: dict, facts: dict) -> None:
    """Arrays and plain facts as one compressed file. It is written to the side first, so that nobody reads half of it."""
    partial = f"{path}.{os.getpid()}.npz"
    np.savez_compressed(partial, **arrays, facts=np.frombuffer(json.dumps(facts, default=float).encode(), np.uint8))
    os.replace(partial, path)


def load(path: str) -> tuple[dict, dict] | None:
    """What :func:`save` wrote, or None when there is no such file."""
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    return arrays, json.loads(arrays.pop("facts").tobytes())
