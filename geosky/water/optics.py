"""The color of water, from what is dissolved and floating in it. NumPy only.

Nobody picks a color here. Water takes light away (absorption) and sends some of it back (backscatter), and both follow
from what is in it:

* the water itself, which takes red and lets blue through (R. M. Pope and E. S. Fry, "Absorption spectrum (380-700 nm)
  of pure water", Applied Optics 36, 1997; scattering after A. Morel, 1974);
* ``peat``, brown matter washed out of soil and leaves, which takes blue (A. Bricaud, A. Morel and L. Prieur,
  "Absorption by dissolved organic matter of the sea in the UV and visible domains", Limnology and Oceanography 26, 1981);
* ``algae``, by their chlorophyll (A. Morel, "Optical modeling of the upper ocean in relation to its biogenous matter
  content", Journal of Geophysical Research 93, 1988);
* ``silt``, fine rock that scatters every color. Soil takes blue as well and gives brown water. Fresh rock flour from under a
  glacier takes next to nothing, and gives milky turquoise (M. Babin and others, "Variations in the light absorption coefficients
  of phytoplankton, nonalgal particles, and dissolved organic matter in coastal waters", Journal of Geophysical Research 108, 2003).

What comes back out of deep water follows H. R. Gordon and others, "A semianalytic radiance model of ocean color", Journal of
Geophysical Research 93, 1988. The three wavelengths stand for the red, green and blue of a picture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WAVELENGTHS = np.array([610.0, 550.0, 465.0])            # nanometers, for red, green and blue
WATER_ABSORBS = np.array([0.2644, 0.0565, 0.0101])       # per meter
WATER_SCATTERS_BACK = 0.5 * 0.00193 * (550.0 / WAVELENGTHS) ** 4.32
REFRACTION = 1.333                                       # how much slower light is in water than in air


@dataclass
class Optics:
    """What water does to light. All arrays hold red, green and blue."""

    absorbs: np.ndarray            # per meter
    scatters_back: np.ndarray      # per meter

    @property
    def fades(self) -> np.ndarray:
        """How fast light dies away with the length of its way through the water, per meter."""
        return 1.05 * (self.absorbs + self.scatters_back)

    @property
    def deep(self) -> np.ndarray:
        """Share of the daylight that comes back out of water too deep to see the bed."""
        share = self.scatters_back / (self.absorbs + self.scatters_back)
        inside = 0.0949 * share + 0.0794 * share ** 2
        return np.pi * 0.52 * inside / (1.0 - 1.7 * inside)

    @property
    def sight(self) -> float:
        """Depth in meters at which a white plate on a line is lost from view (the Secchi depth), about."""
        return float(1.7 / self.fades.min())

    def seen_through(self, depth, way: float = 2.0) -> np.ndarray:
        """Share of the light left after going ``way`` times through ``depth`` meters. Colors on the last axis."""
        return np.exp(-self.fades * np.asarray(depth, np.float64)[..., None] * way)


def water(peat: float = 0.0, algae: float = 0.0, silt: float = 0.0, silt_tone: float = 0.5) -> Optics:
    """Water with ``peat`` (absorption of blue light per meter by dissolved brown matter), ``algae`` (milligrams of chlorophyll per
    cubic meter) and ``silt`` (grams per cubic meter). ``silt_tone`` runs from 0, pale rock flour, to 1, brown soil."""
    absorbs, back = WATER_ABSORBS.copy(), WATER_SCATTERS_BACK.copy()
    absorbs += peat * np.exp(-0.017 * (WAVELENGTHS - 440.0))
    absorbs += np.array([0.018, 0.0213, 0.050]) * max(algae, 0.0) ** 0.65
    back += 0.003 * max(algae, 0.0) ** 0.62 * (550.0 / WAVELENGTHS)
    absorbs += silt * (0.003 + 0.045 * silt_tone) * np.exp(-0.011 * (WAVELENGTHS - 440.0))
    back += 0.010 * silt
    return Optics(absorbs, back)


def with_sight(depth: float, silt: float = 0.0) -> Optics:
    """Ordinary lake or river water in which the bed fades from view over ``depth`` meters. ``silt`` (0 to 1) says how much of
    that is pale rock flour and not brown matter and algae."""
    goal = 1.0 / (2.0 * max(depth, 0.02))                 # down and up again leaves a third
    low, high = 0.0, 1e4
    for _ in range(60):                                   # more of everything never makes water clearer
        amount = 0.5 * (low + high)
        made = _mixture(amount, silt)
        low, high = (amount, high) if made.fades.min() < goal else (low, amount)
    return _mixture(0.5 * (low + high), silt)


def _mixture(amount: float, silt: float) -> Optics:
    brown = (1.0 - silt) ** 4                             # a little rock flour already outweighs what colors a lake
    return water(peat=0.25 * amount * brown, algae=4.0 * amount * brown, silt=(4.0 + 40.0 * silt) * amount, silt_tone=0.04 + 0.56 * brown)


def slant(cos_above):
    """Cosine of the angle light takes under water when it arrives from above at ``cos_above``."""
    return np.sqrt(1.0 - (1.0 - np.square(cos_above)) / REFRACTION ** 2)
