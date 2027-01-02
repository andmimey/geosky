"""Grass through the year: what a date does to a grass spec.

``through_year(spec, time)`` takes a spec for the grass module as it should look in early summer and
returns it as the same field looks at another time: the leaves short and pale in winter, fresh and
growing in spring, in seed and full of flowers in June, yellowing from the tips in late summer. Every
flower keeps its own season, and so does every kind under ``plants``; a ``crop`` stays as the spec has it, for only the farmer knows
when it was sown. Times are fractions of a year from the first of January in the north, as
for the trees (0.25 is the start of April).

The same plants stay in the same places all year, so a sequence of dates shows one field: densities
fall and rise without going to zero, since the grass module deals out its plants layer by layer.
"""

from __future__ import annotations

import numpy as np

from .field import sown
from .grass import DEFAULT_FLOWERS, resolve

# (time of year, value) pairs; between them values change smoothly, and the year closes on itself.
#: height of the leaves against early summer
HEIGHT = ((0.00, 0.62), (0.15, 0.56), (0.24, 0.60), (0.33, 0.80), (0.42, 1.00), (0.55, 1.04), (0.70, 0.98), (0.82, 0.86), (0.92, 0.72))
#: share of dead leaves added to the preset's own
DRYNESS = ((0.00, 0.44), (0.14, 0.52), (0.22, 0.40), (0.30, 0.16), (0.38, 0.02), (0.48, 0.00), (0.58, 0.08), (0.68, 0.14), (0.80, 0.20), (0.90, 0.32))
#: hue: yellower in autumn and winter, bluer when it grows fast
HUE = ((0.00, -0.25), (0.20, -0.20), (0.34, 0.15), (0.45, 0.05), (0.60, -0.10), (0.80, -0.20))
#: brightness of the leaves
LIGHTNESS = ((0.00, 0.95), (0.18, 0.95), (0.33, 1.10), (0.48, 1.00), (0.80, 0.97))
#: seed heads against early summer; the straw of last year's stands on for a while
STALKS = ((0.00, 0.16), (0.20, 0.05), (0.34, 0.05), (0.45, 0.75), (0.52, 1.00), (0.66, 0.85), (0.80, 0.50), (0.92, 0.26))
STALK_HEIGHT = ((0.00, 0.80), (0.25, 0.65), (0.36, 0.55), (0.47, 1.00), (0.70, 1.00), (0.90, 0.88))

#: (first flowers, height of the bloom, last flowers) of each flower of the grass module. Of the tall plants, which are seen whole:
#: when the first come up, from when until when all stand, and when the last has gone.
BLOOM = {
    "daisy": (0.18, 0.36, 0.86), "dandelion": (0.22, 0.32, 0.62), "clover": (0.38, 0.52, 0.78), "red_clover": (0.38, 0.50, 0.78),
    "buttercup": (0.32, 0.42, 0.60), "oxeye": (0.38, 0.48, 0.66), "poppy": (0.40, 0.49, 0.66), "cornflower": (0.42, 0.52, 0.70),
    "yarrow": (0.44, 0.60, 0.84), "plantain": (0.25, 0.50, 0.90),
    "cow_parsley": (0.27, 0.36, 0.46, 0.60), "charlock": (0.32, 0.40, 0.55, 0.74), "hedge_mustard": (0.34, 0.40, 0.62, 0.85),
    "dock": (0.33, 0.40, 0.84, 0.99), "goosefoot": (0.24, 0.34, 0.76, 0.90),
}


def _curve(table, time: float) -> float:
    """Value of a yearly table at ``time``."""
    t = float(time) % 1.0
    x = np.array([p[0] for p in table])
    y = np.array([p[1] for p in table])
    x = np.concatenate([[x[-1] - 1.0], x, [x[0] + 1.0]])
    y = np.concatenate([[y[-1]], y, [y[0]]])
    k = int(np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2))
    s = (t - x[k]) / (x[k + 1] - x[k])
    return float(y[k] + (y[k + 1] - y[k]) * s * s * (3.0 - 2.0 * s))


def _bloom(name: str, time: float) -> float:
    """Share of a flower's plants that stand in flower at ``time``."""
    first, *peak, last = BLOOM.get(name, (0.30, 0.48, 0.75))
    t = float(time) % 1.0
    x = np.clip((t - first) / (peak[0] - first), 0.0, 1.0) if t < peak[0] else np.clip((last - t) / (last - peak[-1]), 0.0, 1.0)
    return float(x * x * (3.0 - 2.0 * x))


def through_year(spec: dict, time: float) -> dict:
    """The grass spec ``spec`` (as it is in early summer) at ``time`` of the year."""
    p, _, _ = resolve(spec)
    out = dict(spec)
    out["height"] = p.height * _curve(HEIGHT, time)
    withered = _curve(DRYNESS, time)
    # a field that was asked for without a dead leaf stays so until leaves die in earnest
    out["dryness"] = min(1.0, p.dryness + withered) if p.dryness > 0 or withered > 0.03 else 0.0
    out["hue_shift"] = float(np.clip(p.hue_shift + _curve(HUE, time), -1.0, 1.0))
    out["lightness"] = p.lightness * _curve(LIGHTNESS, time)
    if p.stalks > 0:
        out["stalks"] = p.stalks * _curve(STALKS, time)
        out["stalk_height"] = p.stalk_height * _curve(STALK_HEIGHT, time)
    if p.flower_density > 0:
        mix = p.flower_mix or DEFAULT_FLOWERS
        total = sum(max(w, 0.0) for w in mix.values())
        # a trace is always left, so that no layer drops out and the others keep their places
        now = {name: max(w, 1e-9) * max(_bloom(name, time), 1e-6) for name, w in mix.items()}
        out["flower_mix"] = now
        out["flower_density"] = p.flower_density * sum(now.values()) / max(total, 1e-9)
    if p.plants:
        asked = [p.plants] if isinstance(p.plants, (dict, str)) else p.plants
        out["plants"] = [{**({"species": e} if isinstance(e, str) else e), "density": one.density * max(_bloom(one.species, time), 1e-6)} for e, one in zip(asked, sown(p.plants))]
    return out
