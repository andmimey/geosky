"""Leaf colors as linear reflectances, and the one function that shifts them.

A living blade reflects a tenth to a fifth of green light, two thirds that of red and a quarter
of blue, and passes on nearly as much as it reflects, shifted toward yellow. That is darker and
less saturated than the green people imagine, which is why grass rendered from a color picker
looks like plastic.
"""

from __future__ import annotations

import colorsys

import numpy as np

FRESH = np.array([0.135, 0.202, 0.045])
YELLOWISH = np.array([0.240, 0.268, 0.062])
BLUISH = np.array([0.084, 0.150, 0.051])
STRAW = np.array([0.61, 0.49, 0.285])
BROWN = np.array([0.30, 0.215, 0.125])
ROOT = np.array([0.20, 0.19, 0.085])


def withers(dryness: float) -> float:
    """1 in any field that has withered blades, falling to 0 as ``dryness`` does below 0.04.

    Ordinary turf holds a few dead blades, brown tips and dry spots however green it is, and that share does not follow
    ``dryness``. Multiplied by this, it is gone in a field that was asked for without any."""
    return min(1.0, max(0.0, dryness) / 0.04)


def shift_green(color, hue: float, dryness: float = 0.0, lightness: float = 1.0) -> np.ndarray:
    """Move a leaf color along the natural range of greens.

    ``hue`` -1 is olive and yellowish, +1 is bluish. ``dryness`` pulls the color toward straw.
    """
    c = np.asarray(color, float)
    h, s, v = colorsys.rgb_to_hsv(*np.clip(c, 0, 1))
    h = h + 0.045 * hue
    s = s * (1.0 - 0.12 * abs(hue))
    out = np.array(colorsys.hsv_to_rgb(h % 1.0, min(s, 1.0), v))
    fade = 0.55 * dryness
    straw = STRAW * (out.sum() / STRAW.sum()) * 1.35
    return (out * (1 - fade) + straw * fade) * lightness
