"""The table of forms, and what a form has to offer. No Blender.

A form is one way of building a plant. To add one, write a module and add a line to :data:`FORMS`. The module holds

* a :class:`~geosky.paramset.ParamSet` with its parameters, named in the table,
* ``HOLDS_ON = True``, if an entry of the spec may say what the plant is ``on``, and
* ``grow(p, moment, seed, place)``, which returns the grown plant: any object with

  - ``bounds()``: the lowest and highest corner, two rows of x, y, z in the plant's own meters,
  - ``facts()``: a dict of plain numbers for the report,
  - ``parts(eyes)``: a list of :class:`~geosky.plants.parts.Surface` and :class:`~geosky.plants.parts.Scatter`, as fine as
    the cameras in ``eyes`` need them,
  - ``foot``: the radius in meters in which it takes up the ground, for grass to keep clear of (0 for none).

``p`` is the filled-in ParamSet, ``moment`` the plant's age and the time of year (:class:`Moment`), and ``place`` says where
it grows and what stands around it (:class:`Place`). Nothing here assumes that a plant stands free, has one stem or is
green: a climber finds the trunk, rock or wall it clings to in ``place``. Coordinates are meters from ``place.origin``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import numpy as np

#: form -> (module, name of its ParamSet, what it builds)
FORMS: dict[str, tuple[str, str, str]] = {
    "ribbed": ("geosky.plants.ribbed", "RibbedParams", "ribbed cactus stems: columns with or without arms, clusters of columns, barrels and globes"),
    "pads": ("geosky.plants.pads", "PadsParams", "cacti built from flat pads that grow on pads"),
    "rosette": ("geosky.plants.rosette", "RosetteParams", "thick leaves in a spiral around a short stem"),
    "climber": ("geosky.plants.climber", "ClimberParams", "shoots that hold on to a trunk, a rock, a wall or the ground, or wind round a stem"),
}


def ramp(x, lo, hi):
    """0 before ``lo``, 1 after ``hi``, and a smooth rise between."""
    t = np.clip((np.asarray(x, dtype=np.float64) - lo) / np.maximum(np.asarray(hi, dtype=np.float64) - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Moment:
    """When a plant is shown. ``age`` counts the years it has been through by the end of this one and may have a fraction;
    ``season`` is how far this year has come, from 0 to 1. So season 1 at age 30 is season 0 at age 31, as for the trees."""

    age: float
    season: float

    @property
    def lived(self) -> float:
        """Years since it came up."""
        return max(self.age - 1.0 + self.season, 0.0)

    def grown(self, start: float, end: float) -> float:
        """Years of growth, for a plant that does all of a year's growing between two times of year."""
        return max(self.age - 1.0 + float(ramp(self.season, start, end)), 0.0)


@dataclass
class Place:
    """Where a plant grows. ``ground_at(x, y)`` gives heights in the world and is None for a level plane at 0. ``wood`` holds
    the skeletons of the scene's trees, ``stones`` its rocks as Blender objects and ``obstacles`` the solids of the spec. ``copied`` says that the plant is repeated on ground it
    knows nothing about. ``on`` is what the entry names for it to hold on to, a :class:`~geosky.plants.support.Support`, and None for the ground;
    ``start`` is the ``position`` of that entry, if it has one, to which the plant comes up nearest; ``shade`` is the trees' light field."""

    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ground_at: object = None
    wood: list = field(default_factory=list)
    stones: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    copied: bool = False
    on: object = None
    start: object = None
    shade: object = None

    def floor(self, x, y) -> np.ndarray:
        """Height of the ground at ``x``, ``y``, all three counted from the origin."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        if self.ground_at is None:
            return np.zeros(len(x)) - self.origin[2]
        return np.asarray(self.ground_at(x + self.origin[0], y + self.origin[1]), float).reshape(len(x)) - self.origin[2]


def load(form: str):
    """The module of a form and its ParamSet."""
    if form not in FORMS:
        raise ValueError(f"Unknown form of plant {form!r}. Known: {', '.join(FORMS)}")
    module, params, _ = FORMS[form]
    module = importlib.import_module(module)
    return module, getattr(module, params)
