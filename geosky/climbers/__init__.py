"""Climbers: plants that grow over something else.

Ivy up a trunk, a creeper over a wall, a vine that winds round a branch and hangs from it. A climber is grown, not
placed: it starts at the foot of its support and spreads over it year by year, the way its species holds on (grow.py). What grew
is shown at any age and on any day of the year (moment.py).

Two calls do everything, and only the second needs Blender::

    from geosky import climbers
    plant = climbers.grow({"species": "ivy", "age": 18, "seed": 4}, support)      # NumPy only
    climbers.build(plant, age=18, season=0.54)                                     # stems, leaves and flowers as objects

``support`` is one of the classes of support.py: a grown tree, a wall, a mesh of triangles, or land given as heights.
"""

from .grow import Growth, Light, grow
from .moment import at
from .params import ENVIRONMENTS, ClimberParams
from .species import SPECIES
from .support import Land, Triangles, Wall, Wood, wall_from

__all__ = ["ENVIRONMENTS", "SPECIES", "ClimberParams", "Growth", "Land", "Light", "Triangles", "Wall", "Wood", "at", "build", "grow", "wall_from"]


def build(*args, **kwargs):
    """Make the objects of a grown climber in Blender. See :func:`geosky.climbers.objects.build`."""
    from .objects import build as make

    return make(*args, **kwargs)
