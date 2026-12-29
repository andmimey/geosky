"""How fast a drop goes: sliding on a surface, falling through air, floating on a river.

On a surface a small drop has no speed to spare. The part of its weight that points down the slope is
held back at the drop's edge, up to a point, and beyond that it is used up by friction inside the
water, so the speed grows in a straight line with the sine of the slope once the drop lets go
(T. Podgorski, J.-M. Flesselles and L. Limat, "Corners, cusps, and pearls in running drops", Physical
Review Letters 87, 036102, 2001; N. Le Grand, A. Daerr and L. Limat, "Shape and motion of drops sliding
down an inclined plane", Journal of Fluid Mechanics 541, 2005). The top speeds in ``SURFACES`` are round
numbers of the right order for a drop on each surface, chosen here and not measured: centimeters per
second on rough bark, some more on stone, and the pace of water running off in sheets on open land.

In the air a drop speeds up until the drag equals its weight. The final speed is the fit of D. Atlas,
R. C. Srivastava and R. S. Sekhon, "Doppler radar characteristics of precipitation at vertical
incidence", Reviews of Geophysics 11, 1973, to the measurements of R. Gunn and G. D. Kinzer, "The
terminal velocity of fall for water droplets in stagnant air", Journal of Meteorology 6, 1949.

A river's speed follows from its depth and fall by Manning's formula.
"""

from __future__ import annotations

import numpy as np

GRAVITY = 9.81
#: For each surface: speed on a vertical face in meters per second, and the sine of the slope that holds a drop still.
SURFACES = {"bark": (0.035, 0.05), "twig": (0.06, 0.05), "rock": (0.08, 0.06), "land": (0.6, 0.0)}
CREEP = 0.12          # a drop fed from behind never quite stops: share of the full speed it keeps on the level
MANNING_GRAVEL = 0.04  # Manning's roughness of a mountain stream over gravel and cobbles


def sliding(sine, surface: str = "bark") -> np.ndarray:
    """Speed in meters per second on a slope whose sine is ``sine`` (1 is a vertical face)."""
    full, hold = SURFACES[surface]
    share = np.clip((np.asarray(sine, np.float64) - hold) / (1.0 - hold), 0.0, 1.0)
    return full * (CREEP + (1.0 - CREEP) * share)


def sliding_time(points: np.ndarray, surface: str = "bark") -> np.ndarray:
    """Seconds at which a drop that slides along ``points`` (n, 3) passes each of them."""
    step = np.diff(points, axis=0)
    size = np.linalg.norm(step, axis=1)
    sine = np.where(size > 0.0, -step[:, 2] / np.maximum(size, 1e-12), 0.0)
    return np.concatenate([[0.0], np.cumsum(size / sliding(sine, surface))])


def terminal(diameter: float = 0.004) -> float:
    """Final speed in meters per second of a drop ``diameter`` meters across (0.0005 to 0.006)."""
    return float(max(9.65 - 10.3 * np.exp(-600.0 * diameter), 0.1))


def falling_time(height, diameter: float = 0.004) -> np.ndarray:
    """Seconds a drop takes to fall ``height`` meters from rest, with drag that grows as the square of its speed."""
    final = terminal(diameter)
    x = GRAVITY * np.maximum(np.asarray(height, np.float64), 0.0) / final ** 2
    # arccosh(exp(x)), written so that a long fall does not overflow
    return final / GRAVITY * (x + np.log1p(np.sqrt(np.maximum(-np.expm1(-2.0 * x), 0.0))))


def flowing(depth, fall, roughness: float = MANNING_GRAVEL) -> np.ndarray:
    """Mean speed in meters per second of a river ``depth`` meters deep that falls ``fall`` meters per meter."""
    return np.maximum(depth, 0.02) ** (2.0 / 3.0) * np.sqrt(np.maximum(fall, 1e-5)) / roughness
