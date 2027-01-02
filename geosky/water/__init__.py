"""Water: where one drop of rain goes once it lands, and what it leaves behind; and ponds, lakes and the sea.

The way of a drop is NumPy only; nothing in it needs Blender. Each kind of surface has its own module, built around one plain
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
``asked``          a ``"drop"`` in the ``"water"`` part of a spec, traced in the scene that was built
=================  =============================================================================

Bodies of water are apart from this. They are found in the land and shaped with NumPy, and drawn by Blender.

=================  =============================================================================
``body``           parameters and presets; from a spec to a surface, and into Blender
``basin``          what land holds water, to which level, how deep; digging a basin
``waves``          wind waves and swell on open water at a time
``surf``           waves that come ashore, break and run up the beach, one like the other
``breakers``       the same for unequal waves that curl over, spill, and run up in tongues
``profile``        the cross-section of a wave while it breaks
``spray``          drops in the air over breaking waves
``stream``         the bed of a river in pools and riffles, and how the water runs over it
``current``        waves that stand over the shallows, and swirls and foam that go along
``river``          the river of a valley put together from these, at a time
``things``         what rocks, trunks and stems do to the water they stand in
``optics``         the color and clearness of water from what is in it
``sheet``          the mesh of the surface, laid out for a camera
``look``           the material of all water, rivers included (Blender)
=================  =============================================================================

:func:`water_over` tells how high the water stands and how deep it is at any place of finished land.

``geosky.wet`` is the part that needs Blender: it reads the relief out of a bark's shader and wets a material.
"""

from .basin import water_over
from .land import drop_on_land, float_down
from .mesh import drop_on_rock
from .path import AFLOAT, FALLING, INSIDE, ON, STATES, Path
from .tree import drop_on_tree
from .trunk import drop_on_bark
from .view import View

__all__ = ["AFLOAT", "FALLING", "INSIDE", "ON", "STATES", "Path", "View", "drop_on_bark", "drop_on_land", "drop_on_rock",
           "drop_on_tree", "float_down", "water_over"]
