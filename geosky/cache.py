"""Parts that take the processor long are worked out once and kept in files: clouds, banks of mist, land.

``GEOSKY_CACHE`` names the folder for them, so that one machine can work them out and another, which only draws, can read them.
On the second machine set ``GEOSKY_CACHE_ONLY=1`` as well: a part that is missing from the folder then stops the build
with its name, where it would otherwise be worked out again, for minutes and on all cores.
"""

from __future__ import annotations

import os


class Missing(RuntimeError):
    """A part is not in the cache of a machine that may not work it out."""


def before_work(what: str) -> None:
    """Call before working out a part that the cache does not hold. Raises :class:`Missing` with ``GEOSKY_CACHE_ONLY``."""
    if os.environ.get("GEOSKY_CACHE_ONLY", "0").strip() not in ("", "0"):
        raise Missing(f"{what} is not in the cache ({os.environ.get('GEOSKY_CACHE') or 'GEOSKY_CACHE is not set'}), and GEOSKY_CACHE_ONLY says not to work it out here. "
                      "Build the same spec without pictures where that is allowed, with the same GEOSKY_CACHE, and bring the folder over")
