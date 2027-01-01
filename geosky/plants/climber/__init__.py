"""Climbers: plants that grow over something else. Ivy up a trunk, a creeper over a wall, a vine that winds round a branch and
hangs from it. Pure NumPy, but for look.py.

A climber starts at the foot of its support (:mod:`geosky.plants.support`) and spreads over it year by year, the way its species
holds on (growth.py); where each leaf goes is settled for good as it grows (leaves.py). What is there at an age and on a day of the
year follows from that (moment.py). Here it is drawn, as fine as the cameras see it: near by with stalks, rootlets and the veins of
the leaves, far off with fewer, larger leaves of two triangles each.
"""

from __future__ import annotations

import numpy as np

from ..forms import Moment, Place
from ..parts import Eyes, Scatter, Surface, unit
from ..support import Land
from . import mesh, models
from .growth import Light, climb
from .moment import at, seasons
from .params import ClimberParams

__all__ = ["HOLDS_ON", "ClimberParams", "grow"]

#: an entry of this form may say what the plant is ``on``
HOLDS_ON = True
#: length of a leaf or leaflet in pixels from which each level of models.LEVELS after the first is used
FINER = (3.0, 12.0, 60.0)
#: the same for the flowers of a cluster, which are this long
FLOWER, FLOWER_FINER = 0.0175, (1.2, 8.0, 45.0)
#: a leaf smaller than this many pixels across is not drawn for itself: a share of the leaves is drawn, as much larger
LEAST, FEWEST = 2.4, 0.03
#: length of a rootlet, and of a tendril with its pads, and the pixels of it from which each level is used; below the first there is none
HOLD, HOLD_FINER = {"rootlets": 0.006, "pads": 0.025}, (1.5, 6.0, 24.0)


def grow(p: ClimberParams, moment: Moment, seed: int, place: Place) -> "Grown":
    """Grow a climber over what it is on, which is the ground if ``place`` names nothing."""
    held, ground = place.on, place.ground_at
    if held is None:
        level = float(place.origin[2])
        # copies stand on ground that this one knows nothing about
        held = Land((lambda x, y: np.full(np.shape(x), level)) if place.copied or ground is None else ground)
    start = place.start if place.on is not None else place.origin
    plant = climb(p, held, seasons(moment.age), seed, None if start is None else np.asarray(start, float)[:2], Light(place.shade))
    return Grown(plant, at(plant, moment.age, moment.season), place)


class Grown:
    """A climber at one moment, in meters from ``place.origin``."""

    def __init__(self, plant, now, place: Place):
        self.plant, self.now, self.p, self.seed = plant, now, plant.params, plant.seed
        here = np.asarray(place.origin, float)
        now.stems.pos = now.stems.pos - here
        for piece, names in ((now.leaves, ("foot", "base")), (now.flowers, ("base",)), (now.holdfasts, ("base",))):
            for name in names:
                setattr(piece, name, getattr(piece, name) - here)
        self._area = models.area(self.p)

    def bounds(self) -> np.ndarray:
        points = np.concatenate([self.now.stems.pos, self.now.leaves.base, self.now.flowers.base])
        return np.stack([points.min(axis=0), points.max(axis=0)])

    def facts(self) -> dict:
        now, stems = self.now, self.now.stems
        low, high = self.bounds()
        child = np.nonzero(stems.parent >= 0)[0]
        way = np.linalg.norm(stems.pos[child] - stems.pos[stems.parent[child]], axis=1).sum()
        return {"height_m": round(float(high[2] - stems.pos[stems.parent < 0][:, 2].min()), 3), "width_m": round(float(max(high[:2] - low[:2])), 3), "leaves": len(now.leaves.size),
                "leaf_area_m2": round(float((now.leaves.size ** 2).sum() * self._area), 2), "flower_clusters": len(now.flowers.size), "stem_m": round(float(way), 1),
                "thickest_stem_cm": round(float(stems.radius.max()) * 200.0, 1)}

    @property
    def foot(self) -> float:
        """Ground cover keeps the grass out where its leaves are; what climbs takes up no ground."""
        leaves = self.now.leaves.base
        return float(np.quantile(np.linalg.norm(leaves[:, :2], axis=1), 0.8)) if self.plant.support.kind == "land" and len(leaves) else 0.0

    # ------------------------------------------------------------------------ drawing
    def parts(self, eyes: Eyes) -> list:
        now, p = self.now, self.p
        out: list[Surface | Scatter] = [mesh.stems(now, p.fuse, eyes.grain, self.seed)]
        if len(now.leaves.size):
            out += [mesh.stalks(now.leaves, p.stalk_width, eyes.grain), self._leaves(eyes)]
        if len(now.flowers.size):
            out.append(self._flowers(eyes))
        if len(now.holdfasts.size):
            out.append(self._holdfasts(eyes))
        return out

    def _scatter(self, name: str, kinds: np.ndarray, variant: np.ndarray, make, points, along, outward, scale, **attributes) -> Scatter:
        """Copies of the models ``make(kind)``, of which only the kinds that occur are made."""
        used, which = np.unique(kinds, return_inverse=True)
        shapes = [shape for kind in used for shape in make(int(kind))]
        frames = np.stack([outward, np.cross(along, outward), along], axis=-1)            # a model has its upper side toward +X and points along +Z
        key = f"climber {name} {used.tolist()} {sorted(self.p.to_dict().items())}"
        return Scatter(name, key, shapes, points, frames, scale, which * (len(shapes) // max(len(used), 1)) + variant, attributes)

    def _leaves(self, eyes: Eyes) -> Scatter:
        leaf, p = self.now.leaves, self.p
        fine = eyes.grain(leaf.base)
        scale = leaf.size * mesh.stand_in((leaf.rand * 9973.0) % 1.0, np.clip((np.sqrt(self._area) * leaf.size / fine / LEAST) ** 2, FEWEST, 1.0), 2)
        keep = np.nonzero(scale > 0.0)[0]
        scale = scale[keep]
        one = p.leaf_length * (p.leaflet_length if p.leaf_type in ("fan", "pinnate") else 1.0)
        level = np.searchsorted(FINER, one * scale / fine[keep])
        step = np.zeros(len(keep), np.int64)
        if models.ripens(p):  # leaves between two steps go to one or the other by their number
            last = len(models.RIPENESS) - 1
            step = np.rint(np.clip(leaf.plain[keep] * last + (leaf.rand[keep] * 104729.0) % 1.0 - 0.5, 0, last)).astype(np.int64)
        steps = len(models.RIPENESS)
        return self._scatter("leaves", level * steps + step, ((leaf.rand[keep] * 7919.0) % 1.0 * models.VARIANTS).astype(np.int64),
                             lambda kind: models.leaves(p, models.LEVELS[kind // steps], kind % steps), leaf.base[keep], leaf.tip[keep], leaf.face[keep], scale,
                             gs_light=leaf.light[keep], gs_rand=leaf.rand[keep], gs_turned=leaf.turned[keep], gs_young=leaf.young[keep])

    def _flowers(self, eyes: Eyes) -> Scatter:
        f, p = self.now.flowers, self.p
        level = np.searchsorted(FLOWER_FINER, FLOWER * f.size / eyes.grain(f.base))
        stage = np.clip(np.rint(f.stage * (models.STAGES - 1)), 0, models.STAGES - 1).astype(np.int64)
        turn = 2.0 * np.pi * ((f.key * 0.7548777) % 1.0)
        side = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))], axis=1)
        side = unit(side - (side * f.way).sum(axis=1, keepdims=True) * f.way)
        return self._scatter("flowers", level * models.STAGES + stage, f.key % models.CLUSTERS, lambda kind: models.racemes(p, models.LEVELS[kind // models.STAGES], kind % models.STAGES),
                             f.base, f.way, side, f.size, gs_light=f.light, gs_rand=(f.key * 0.6180339) % 1.0)

    def _holdfasts(self, eyes: Eyes) -> Scatter:
        h, p = self.now.holdfasts, self.p
        level = np.searchsorted(HOLD_FINER, HOLD[p.holdfast] * h.size / eyes.grain(h.base))
        keep = np.nonzero(level)[0]
        # a tendril leaves on the side away from the leaf; turning the model half way round puts it there
        along = h.heading[keep] * h.side[keep, None]
        return self._scatter("holdfasts", level[keep], h.key[keep] % models.HOLDS, lambda kind: models.holdfasts(p, models.LEVELS[kind]), h.base[keep], along,
                             h.normal[keep], h.size[keep], gs_light=h.light[keep], gs_rand=(h.key[keep] * 0.6180339) % 1.0)
