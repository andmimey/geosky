"""Water: where one drop of rain goes once it lands, and what it leaves behind.

NumPy only; nothing here needs Blender. Each kind of surface has its own module, built around one plain
function on arrays, and all of them return a :class:`~geosky.water.path.Path`: points in the world, a time for each, and
what the drop does on each stretch (on a surface, falling, inside a crack, afloat).

=================  =============================================================================
``tree``           stemflow and drip: along a grown tree's wood, off it where it droops
``trunk``          down unrolled bark, in the furrows of its relief
``land``           down terrain to its river, and away on the river
``mesh``           over a rock to a crack, an overhang or the ground
``heights``        the kernel for anything given as heights on a grid
``speed``          how fast: sliding, falling, flowing
``trail``          the wet trail a drop leaves, as maps or as values at the points of a mesh
``view``           where a point is in a camera's picture
``asked``          the ``"water"`` part of a spec, traced in the scene that was built
=================  =============================================================================

``geosky.wet`` is the part that needs Blender: it reads the relief out of a bark's shader and wets a material.
"""

from .land import drop_on_land, float_down
from .mesh import drop_on_rock
from .path import AFLOAT, FALLING, INSIDE, ON, STATES, Path
from .tree import drop_on_tree
from .trunk import drop_on_bark
from .view import View

__all__ = ["AFLOAT", "FALLING", "INSIDE", "ON", "STATES", "Path", "View", "drop_on_bark", "drop_on_land", "drop_on_rock",
           "drop_on_tree", "float_down"]
