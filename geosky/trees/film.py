"""Trees filmed as they grow: time passes, and each tree goes through its seasons in it.

:class:`Growth` grows a stand of trees once, keeps every year of it, and shows the stand at any moment
in between. Each tree follows its own calendar (phenology.py), so an oak leafs out, turns, sheds and
stands bare once in every year of the film, while a spruce beside it pushes pale shoots in June and is
green all winter. ``times`` are the moments of the pictures and ``aim`` holds the camera for each of them::

    film = Growth([{"species": "english_oak", "age": 21}, {"species": "norway_spruce", "age": 21, "position": [7, 1]}],
                  {"years": 18, "per_year": 6})
    film.shoot({n: f"frames/{n:04d}.png" for n in range(1, len(film.times) + 1)})

What changes in a year is bunched: weeks of nothing, then every leaf at once. Pictures at even dates
would jump over the busy weeks, so ``moments`` spaces them by how much there is to see. The older
view, one picture a year with the seasons left out, is ``{"steps": true}``.

Everything up to :meth:`Growth.show` is numpy.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..paramset import P, ParamSet
from .leaf_year import END, follow
from .litter import Litter, LitterParams, show_branches
from .phenology import Year, calendar_for, extension, leaf_state
from .topology import unit_hash

#: the moment that stands for a whole year in the view without seasons: shoots are done, leaves still green
MIDSUMMER = 0.66
#: what leaves, their color and new shoots each add to the change seen in a year, against time itself passing
SEEN = {"size": 1.0, "turned": 0.8, "fallen": 1.0, "shoots": 0.4, "time": 0.25}


@dataclass
class FilmParams(ParamSet):
    # -------------------------------------------------------------------- time
    years: int = P(0, 0, 500, "Growing seasons to film, the last ones of the oldest tree's life. A tree of age 21 filmed for 18 years is 3 years old in the first picture. 0 films from the first year.", "time")
    per_year: int = P(6, 1, 365, "Pictures in each year. 4 names the seasons, 6 to 8 reads as seasons passing, 24 and more shows the leaves open and fall.", "time")
    moments: list = P([], doc="Times of year of those pictures, 0 for the first of January to 1, the same in every year: [0.12, 0.35, 0.6, 0.84, 0.9, 0.97]. Leave empty to have them placed so that the trees change by about the same amount from each picture to the next.", group="time")
    steps: bool = P(False, doc="True leaves the seasons out: one picture a year, in full leaf, so the trees grow in yearly steps. Use it to compare ages. moments then holds one time of year, summer when empty.", group="time")
    every: int = P(1, 1, 50, "Film only every so many years. For long lives.", "time")
    times: list = P([], doc="The time of every picture, in years from the first of January of the first year filmed: [0.47, 0.6, 0.85, 1.1]. Use it for a film that starts or ends part way through a year, or that takes more pictures in the years when there is more to see. Leave empty to have the pictures placed by the parameters above; when given, those other than years are not used.", group="time")

    # ------------------------------------------------------------------ camera
    azimuth: float = P(180.0, 0.0, 360.0, "Compass bearing of the camera as seen from the trees: 180 stands south of them and looks north.", "camera")
    eye_height: float = P(1.6, 0.05, 200.0, "Height of the camera above the ground in meters. It looks level, so trunks stay upright.", "camera")
    lens: float = P(50.0, 8.0, 400.0, "Focal length in millimeters. 85 and longer stands far back, so trees at different distances keep their true sizes.", "camera")
    fill: float = P(0.8, 0.1, 1.0, "Most of the picture height the trees may take, from the ground up. The camera pulls back as they grow to stay within it.", "camera")
    foot: float = P(0.1, 0.0, 0.9, "Where the ground at the foot of the trees sits in the picture, as a share of its height from the bottom edge.", "camera")
    side: float = P(0.07, 0.0, 0.45, "Room kept free at the left and right edge, as a share of the picture width. Half as much is kept under the ground given with keep.", "camera")
    pull_back: bool = P(True, doc="True lets the camera retreat, slowly and evenly, as the trees grow. False keeps it where it needs to be for the last picture, so the trees grow into the frame.", group="camera")

    # ------------------------------------------------------------------ ground
    litter: dict | None = P(None, doc="Leaves in the air and on the ground under trees that shed, and the dead branches that came down: LitterParams overrides (see litter.py), {} for the defaults. The number of leaves is that of the last year; a younger tree drops fewer. Leave empty for bare ground.", group="ground")


def moments(calendars, count: int) -> list[float]:
    """``count`` times of year that are about equally far apart in what they show, for trees with these calendars.

    The first falls in late winter, when little happens. The same list serves every year, so the
    step from the last picture of a year to the first of the next is of the same size as the others.
    """
    t = np.linspace(0.0, 1.0, 1025)
    seen = SEEN["time"] * t
    for cal in calendars:
        evergreen = cal.turn is None
        states = [leaf_state(cal, x, evergreen) for x in t]
        for key in ("size", "turned", "fallen"):
            values = np.array([s[key] for s in states])
            if not (evergreen and key == "fallen"):       # old needles go unseen
                seen = seen + SEEN[key] * (values - values[0]) / len(calendars)
        seen = seen + SEEN["shoots"] * extension(cal, t) / len(calendars)
    share = seen / seen[-1]
    return [round(float(x), 4) for x in np.interp((np.arange(count) + 0.12) / count, share, t)]


class _Leaves(Litter):
    """Fallen leaves of a tree that is filmed for many years: it drops more of them as its crown grows,
    and never more than it carried."""

    def __init__(self, tree, spec: dict, **where):
        self.most = max(max(self._twigs(crown) for crown in tree.crowns), 1)
        on_a_twig = np.mean([len(leaves) for _, leaves in tree.twigs.models[END]])
        spec = {**spec, "leaves": min(int(spec.get("leaves", LitterParams.leaves)), int(self.most * on_a_twig))}
        super().__init__(tree, spec, **where)

    @staticmethod
    def _twigs(crown) -> int:
        return int((crown.leafy & (crown.kind == END)).sum())

    def _shed(self, crown, year: int) -> dict:
        shed = super()._shed(crown, year)
        keep = unit_hash(shed["id"], 97_001) < self._twigs(crown) / self.most
        return {k: v[keep] for k, v in shed.items()}


class Growth:
    """A stand of trees through the years of its growth.

    ``specs`` is one tree spec or a list of them, as for ``tree.build``; ``age`` is the age a tree has reached
    at the end of the film, and younger trees are planted later. The trees shade each other as they
    grow. ``film`` holds FilmParams overrides. Times are counted in years from the first of January
    of the first year filmed. ``sampler`` and ``inside`` describe the ground, as for :class:`~geosky.trees.litter.Litter`;
    trees without a height of their own are planted on it. ``keep`` (n, 3) are points that the camera has to
    keep in the picture as well as the trees, such as the outline of an island they stand on.

    Every year of every tree is kept, about 0.3 kB for each node, and a stand of dozens of trees has a million
    nodes and more. ``part`` (first, last) says which pictures of the film this run will show, by their numbers from 1.
    The stand then grows as it does for the whole film, but only as far as those pictures need, and keeps only their
    years. Twigs are the same as in the whole film, so a film can be made in parts. The camera path and the litter
    look at the whole film: with ``part`` the caller sets the camera, and ``litter`` is refused.
    """

    def __init__(self, specs, film: dict | None = None, env=None, sampler=None, inside=None, keep=None, part=None):
        from . import tree as trees
        from .sim import Environment, Stand, Tree

        specs = [specs] if isinstance(specs, dict) else list(specs)
        self.p = p = FilmParams.from_dict(dict(film or {}))
        self.specs, self.sampler, self.inside = specs, sampler, inside
        self.keep = np.zeros((0, 3)) if keep is None else np.asarray(keep, np.float64)
        env = env or Environment()
        ages = [trees._age(s) for s in specs]
        span = max(ages)
        if span < 2:
            raise ValueError("a film of growth needs a tree with an age of at least 2 years")
        # a tree in its first spring is a seed: the film starts when there is something to see
        self.years = min(p.years or span - 1, span - 1)
        start = span - self.years
        self.resolved, stand = [], []
        for i, (spec, age) in enumerate(zip(specs, ages)):
            origin = trees._origin(spec)
            if sampler is not None and len(spec.get("position", ())) < 3:
                origin[2] = float(sampler.height_at(origin[0], origin[1])) - 0.03
            res = trees.resolve(spec)
            t = Tree(res["params"], seed=int(spec.get("seed", i)), origin=origin, planted=span - age, env=env,
                     name=f"{spec.get('name', spec.get('species', 'tree'))}_{i}")
            t.events = list(spec.get("events", []))
            self.resolved.append(res)
            stand.append(t)
        self.names = [t.name for t in stand]
        self.calendars = [calendar_for(res["params"]) for res in self.resolved]
        self.moments = self._moments()
        #: the time of every picture
        self.times = [k + m for k in range(0, self.years, p.every) for m in self.moments]
        if p.times:
            self.times = sorted(float(t) for t in p.times)
            if self.times[0] < 0.0 or self.times[-1] > self.years:
                raise ValueError(f"times of a film of {self.years} years lie between 0 and {self.years}")
        self.part = part
        first, last = 0, self.years - 1
        if part is not None:
            if p.litter is not None:
                raise ValueError("litter needs the whole film: leave out part, or litter")
            if not 1 <= part[0] <= part[1] <= len(self.times):
                raise ValueError(f"part {tuple(part)} is not within the pictures 1 to {len(self.times)}")
            first, last = (min(int(self.times[n - 1]), last) for n in part)
        #: per tree, the years kept, the time at which the first of them begins, and its twigs before that
        self.lives: list[list] = [[] for _ in specs]
        self.begins = [self.years] * len(specs)
        self.earlier: list = [None] * len(specs)
        latest: list = [None] * len(specs)

        def keep(st, year):
            k = year - start                    # the state in which year k of the film begins
            for i, t in enumerate(stand):
                if k < 0 or t.age == 0:
                    continue
                before, latest[i] = latest[i], t.skeleton()
                if before is None:
                    self.begins[i] = max(k, first)
                    continue
                passed = Year(before, latest[i], self.calendars[i])
                if k <= first:
                    self.earlier[i] = follow(passed, self.earlier[i], {name: getattr(self.resolved[i]["mesh"], name) for name in ("shed", "shed_wood")})
                else:
                    self.lives[i].append(passed)

        Stand(stand, env=env).grow(start + last + 1, on_year=keep)
        self._path: dict | None = None
        self._trees: list | None = None
        self._ground: list = []

    def _moments(self) -> list[float]:
        given = sorted(float(np.clip(m, 0.0, 1.0)) for m in self.p.moments)
        if self.p.steps:
            return given[:1] or [MIDSUMMER]
        return given or moments(list(dict.fromkeys(self.calendars)), self.p.per_year)

    # ------------------------------------------------------------------ camera
    def _axes(self) -> tuple[np.ndarray, np.ndarray]:
        a = math.radians(self.p.azimuth)
        toward = np.array([math.sin(a), math.cos(a)])          # from the trees to the camera
        return toward, np.array([-toward[1], toward[0]])        # and to the right of the picture

    def camera_path(self, aspect: float = 1.0) -> dict:
        """Distance of the camera, and what it looks at, for every picture.

        The camera looks in one direction and only ever moves back; it slides sideways a little if one
        tree grows wider than the other, to keep the group in the middle.
        Returns ``center`` (the point at the foot of the trees), ``distance`` and ``shift``, one per picture.
        """
        if self.part is not None:
            raise ValueError("the camera path needs the whole film: leave out part, or set the camera yourself")
        p = self.p
        toward, right = self._axes()
        tan = 18.0 / p.lens                                     # half the longer side of the picture, at distance 1
        tan_h, tan_v = (tan, tan / aspect) if aspect >= 1 else (tan * aspect, tan)
        ends = []
        for k in range(self.years + 1):
            crowds = []
            for life, begin in zip(self.lives, self.begins):
                if life and k >= begin:
                    j = min(k - begin, len(life))
                    crowds.append((life[j].before if j < len(life) else life[-1].after).pos)
            ends.append(np.concatenate(crowds))
        foot = np.mean([life[0].after.origin for life in self.lives if life], axis=0)

        def middle(points):
            across = (np.concatenate([points, self.keep])[:, :2] - foot[:2]) @ right
            return 0.5 * (across.min() + across.max())

        aside = np.linspace(middle(ends[0]), middle(ends[-1]), self.years + 1)

        def distance(points, reach, k, below=False):
            x = np.abs((points[:, :2] - foot[:2]) @ right - aside[k]) + reach
            depth = (points[:, :2] - foot[:2]) @ toward
            z = points[:, 2] - foot[2] + reach
            low, high = depth.max() + 0.5, depth.max() + 4000.0
            for _ in range(48):
                d = 0.5 * (low + high)
                wide = (x / (d - depth)).max() <= tan_h * (1.0 - 2.0 * p.side)
                tall = ((z - p.eye_height) / (d - depth) + p.eye_height / d).max() <= 2.0 * tan_v * p.fill
                deep = below and ((z - p.eye_height) / (d - depth) + p.eye_height / d).min() < -2.0 * tan_v * (p.foot - 0.5 * p.side)
                low, high = (low, d) if wide and tall and not deep else (d, high)
            return high

        need = np.array([distance(q, 0.25, k) for k, q in enumerate(ends)])
        if len(self.keep):
            need = np.maximum(need, [distance(self.keep, 0.0, k, below=p.foot > 0.5 * p.side) for k in range(len(ends))])
        cal = self.calendars[0]
        year = np.minimum(np.floor(self.times).astype(int), self.years - 1)
        out = extension(cal, np.asarray(self.times) - year)
        wanted = need[year] + (need[year + 1] - need[year]) * out
        path = _retreat(wanted) if p.pull_back else np.full(len(wanted), need.max())
        shift = 0.5 - p.foot - p.eye_height / (2.0 * tan_v * path)
        center = foot + np.linspace(aside[0], aside[-1], len(path))[:, None] * np.array([*right, 0.0])
        return {"center": center, "distance": path, "shift": shift * (1.0 if aspect <= 1 else 1.0 / aspect), "needed": wanted}

    def aim(self, index: int):
        """Put the camera where it stands for picture ``index`` (from 0) and return it."""
        import bpy

        from .. import scene

        if self._path is None:
            r = bpy.context.scene.render
            self._path = self.camera_path(r.resolution_x / r.resolution_y)
        path = self._path
        toward, _ = self._axes()
        c, d = path["center"][index], float(path["distance"][index])
        spot = (c[0] + d * toward[0], c[1] + d * toward[1], c[2] + self.p.eye_height)
        camera = scene.look_at(spot, (c[0], c[1], spot[2]), lens=self.p.lens)
        camera.data.shift_y = float(path["shift"][index])
        return camera

    # ------------------------------------------------------------------- scene
    def show(self, time: float, collection=None) -> list[dict]:
        """Put every tree in the scene as it is at ``time``, in place of what was shown before. Returns their reports."""
        from .tree import Seasons

        if self._trees is None:
            cache: dict = {}
            self._trees, self._ground = [], []
            for spec, res, life, name, earlier in zip(self.specs, self.resolved, self.lives, self.names, self.earlier):
                shown = Seasons.of(life, res, name, seed=int(spec.get("seed", 0)), bark_seed=0, twig_cache=cache,
                                   foliage=spec.get("foliage_on", True), earlier=earlier) if life else None
                sheds = shown is not None and self.p.litter is not None and shown.twigs is not None and not shown.twigs.p.evergreen
                self._trees.append(shown)
                self._ground.append(_Leaves(shown, self.p.litter, sampler=self.sampler, inside=self.inside) if sheds else None)
        reports = []
        for shown, fallen, begin in zip(self._trees, self._ground, self.begins):
            if shown is None or time < begin:
                continue
            report = shown.show(time - begin, collection)["report"]
            if fallen is not None:
                report["litter"] = fallen.show(time - begin, collection)["report"]
                self._lay_branches(shown, time - begin, collection)
            reports.append(report)
        return reports


    def _lay_branches(self, shown, time: float, collection=None) -> None:
        """Dead branches on the ground: those that came down this year and the year before. Older ones have rotted."""
        import bpy

        name = f"{shown.name}_branches_down"
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.meshes.remove(old.data)                    # takes the object with it
        k = max(min(int(time), len(shown.years) - 1) - 1, 0)
        recent = SimpleNamespace(name=shown.name, years=shown.years[k:k + 2], _bark=shown._bark)
        show_branches(recent, time - k, sampler=self.sampler, inside=self.inside, collection=collection)

    def shoot(self, paths: dict, force: bool = False, before=None) -> None:
        """Render the pictures of ``paths``, which maps their numbers (from 1) to files, and print a line for each.

        Pictures that exist are left alone unless ``force`` is set. A picture gets its name only once
        it is finished, so an interrupted film can be taken up again. ``before(time)`` is called ahead of each
        picture, for a scene that changes other things with the time.
        """
        from time import time as clock

        from .. import render

        for number, path in sorted(paths.items()):
            if os.path.exists(path) and not force:
                continue
            started, time = clock(), self.times[number - 1]
            if before is not None:
                before(time)
            reports = self.show(time)
            built = clock()
            part = f"{os.path.splitext(path)[0]}.part.png"
            render.still(part, camera=self.aim(number - 1))
            os.replace(part, path)
            sizes = ", ".join(f"{r['height_m']} m {r['season']}" for r in reports)
            print(f"FRAME {number}/{len(self.times)} time {time:.3f} ({sizes}) build {built - started:.1f} s, render {clock() - built:.1f} s", flush=True)


def _retreat(wanted: np.ndarray) -> np.ndarray:
    """An even path that never goes below ``wanted`` and never comes back: its running maximum, smoothed."""
    n = len(wanted)
    level = np.maximum.accumulate(wanted)
    if n < 4:
        return level
    pad, width = n, max(0.09 * n, 1.0)
    k = np.exp(-0.5 * (np.arange(-pad, pad + 1) / width) ** 2)
    k /= k.sum()
    m = max(n // 6, 2)

    def smoothed(x):
        # carry each end on at its own slope, so that smoothing does not flatten it
        first, last = (x[m] - x[0]) / m, (x[-1] - x[-1 - m]) / m
        run = np.concatenate([x[0] - first * np.arange(pad, 0, -1), x, x[-1] + last * np.arange(1, pad + 1)])
        return np.convolve(run, k, mode="same")[pad:pad + n]

    # lift the path where it cuts a corner, a little at a time; what is left at the end is lifted as a whole
    aim = level
    for _ in range(30):
        aim = np.maximum.accumulate(aim + np.maximum(level - smoothed(aim), 0.0))
    path = np.maximum.accumulate(smoothed(aim))
    return path * max(float((level / path).max()), 1.0)


def describe() -> list[dict]:
    """The parameter table."""
    return FilmParams().describe()
