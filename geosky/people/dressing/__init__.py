"""Sewn clothes: drafted to a body's own measures, sewn and draped round it by a cloth solver, and kept.

    from geosky.people import dressing
    path = dressing.wear(identity, rotations)            # from the wardrobe, or newly made in some minutes
    dressing.use(solve)                                  # another solver: solve(data, job, **more) -> positions, report
"""
from .solver import MissingSolver, available, solve, use       # noqa: F401
from .wardrobe import NotWorn, find, key, wear                 # noqa: F401
