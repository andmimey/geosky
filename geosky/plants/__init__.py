"""Plants that are neither trees nor grass: cacti, rosette succulents and climbers, and whatever form comes next.

A species (:mod:`~geosky.plants.species`) names its *form*, which is how it is built. Every form is a module of its own,
listed in one table (:mod:`~geosky.plants.forms`), and works in plain NumPy: it grows a plant and hands over its surfaces
and scattered pieces (:mod:`~geosky.plants.parts`). :mod:`~geosky.plants.build` turns those into Blender objects, whatever
the form, and :mod:`~geosky.plants.materials` colors them. What a climber can hold on to is in
:mod:`~geosky.plants.support`.
"""
