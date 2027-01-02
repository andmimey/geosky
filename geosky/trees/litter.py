"""What comes down from a tree through the year: leaves in the air, leaves on the ground, dead branches.

:class:`Litter` follows the leaves of a tree shown with :class:`~geosky.trees.tree.Seasons`. A sample of
them is followed one by one: each lets go of its own twig on the day that twig sheds it, drifts down
with the wind and has one fixed landing place, where it stays until a later wind takes it. So the
ground fills up under and downwind of the crown while the crown empties, and thins out slowly
afterwards; between two moments nothing is dealt out anew.

    tree = Seasons({"species": "english_oak", "age": 32}, years=2)
    fallen = Litter(tree, {"wind": 0.6, "wind_direction": 100}, sampler=land["sampler"], inside=land["sampler"].on_turf)
    for t in (0.80, 0.85, 0.90):
        tree.show(t)
        fallen.show(t)

A leaf really falls for ten seconds or so, and in a sequence with days between its pictures no leaf
would be seen twice. ``airtime`` stretches the fall over as large a part of the year as you like, so
the same leaf is seen drifting down through several pictures.

On an island or a roof, ``inside`` tells where there is ground. Leaves that miss it fall on past the
edge and are gone; so do leaves the wind sweeps over the edge later.

Everything up to :meth:`Litter.at` is numpy; :meth:`Litter.show` makes the Blender objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from .leaf_parts import FOLIAGE
from .mesh import UP, TwigPoints
from .topology import unit_hash


@dataclass
class LitterParams(ParamSet):
    # ------------------------------------------------------------------ leaves
    leaves: int = P(26000, 0, 400000, "Leaves followed through each autumn. They stand for all the leaves of the tree, so this sets how thickly the ground is covered: 100 per square meter of crown shade is a loose scatter, 400 a carpet.", "leaves")
    airborne: int = P(260, 0, 20000, "Leaves in the air when the fall is at its height. 0 for a still day, 250 for a breeze, 900 for a windy week. Most of them are in front of the crown or behind it.", "leaves")
    airtime: float = P(0.07, 0.0, 1.0, "Share of the year over which a fall of ten meters is spread. 0.03 is eleven days. Use about five times the step between the pictures of a sequence, so each leaf is seen on its way. For a single picture it does not matter.", "leaves")
    size: float = P(1.0, 0.2, 3.0, "Size of fallen leaves against those on the tree.", "leaves")
    curl: float = P(0.6, 0.0, 2.0, "How far fallen leaves curl up as they dry. 0 is pressed flat, 0.6 natural for oak, 1.2 crisp and rolled.", "leaves")

    # -------------------------------------------------------------------- wind
    wind: float = P(0.30, 0.0, 10.0, "Mean wind in meters a second while leaves fall. A leaf sinks about a meter a second, so at 0.5 a leaf from eight meters up lands four meters downwind.", "wind")
    wind_direction: float = P(100.0, 0.0, 360.0, "Compass bearing the wind blows toward.", "wind")
    gusts: float = P(0.6, 0.0, 2.0, "How unequal the wind is from leaf to leaf. 0 moves the whole crown's shadow of leaves sideways; 1 spreads some far downwind.", "wind")

    follow: float = P(5.0, 0.0, 100.0, "On an island: how many meters below and beyond its edge falling leaves are still shown, at most; each is gone at a distance of its own. A leaf far from the rim reads as a speck, so keep it to a few meters.", "wind")

    # ------------------------------------------------------------------ ground
    lift: float = P(0.10, 0.0, 1.0, "Height in meters at which grass holds the leaves that land on it; they lie anywhere from there down. A little less than the height of the grass, 0 on bare ground.", "ground")
    thinning: float = P(0.85, 0.0, 1.0, "Share of the leaves on the ground that are gone four months later. 0.3 in a still wood, 0.85 on open grass.", "ground")
    swept: int = P(26, 0, 5000, "Leaves seen skimming over the ground at a time while the wind clears it.", "ground")


#: how much of ``airtime`` the leaves take that come down without being shown in the air
UNSEEN = 0.08
#: a falling leaf rocks once from side to side in this many meters
ROCKING = 2.6


def _hash(ids, salt: int) -> np.ndarray:
    return unit_hash(ids, 7_000_003 * salt + 17)


def _normal(ids, salt: int) -> np.ndarray:
    return np.sqrt(-2.0 * np.log(np.maximum(_hash(ids, salt), 1e-7))) * np.cos(2.0 * np.pi * _hash(ids, salt + 501))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Litter:
    """The fallen and falling leaves of one tree. ``tree`` is a :class:`~geosky.trees.tree.Seasons`.

    ``spec`` holds LitterParams overrides. ``sampler`` gives the height and slope of the ground (see the
    terrain and island modules; without one the ground is level at the foot of the tree) and
    ``inside(x, y)`` is true where there is ground at all.
    """

    def __init__(self, tree, spec: dict | None = None, sampler=None, inside=None, seed: int = 0):
        self.tree, self.p = tree, LitterParams.from_dict(dict(spec or {}))
        self.sampler, self.inside, self.seed = sampler, inside, int(seed)
        self.foot = np.asarray(tree.years[0].before.origin, np.float64)
        self._shown, self._library = [], None
        parts = []
        # the leaves of every year shown, and what is left of those from the autumn before the first
        for k, crown in [(-1, tree.crowns[0]), *enumerate(tree.crowns)]:
            parts.append(self._shed(crown, k))
        self.table = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        self._choose_seen()

    # ------------------------------------------------------------------- life of a leaf
    def _ground(self, x, y) -> np.ndarray:
        return np.full(np.shape(x), self.foot[2]) if self.sampler is None else np.asarray(self.sampler.height_at(x, y), np.float64)

    def _has_ground(self, x, y) -> np.ndarray:
        return np.ones(np.shape(x), bool) if self.inside is None else np.asarray(self.inside(x, y), bool)

    def _shed(self, crown, year: int) -> dict:
        """The leaves followed through one autumn: where and when each lets go, lands and is swept off."""
        p = self.p
        twigs = np.nonzero(crown.leafy & (crown.kind != 1))[0]
        n = p.leaves if len(twigs) else 0
        ids = np.arange(n, dtype=np.int64) + (year + 2) * 10_000_000 + self.seed * 101
        # end twigs carry most of the leaves; every one of them sheds its share
        row = twigs[np.minimum((_hash(ids, 1) * len(twigs)).astype(np.int64), len(twigs) - 1)] if n else np.zeros(0, np.int64)
        start = crown._place[row] + 0.12 * np.stack([_normal(ids, s) for s in (2, 3, 4)], axis=1) if n else np.zeros((0, 3))
        lets_go = year + crown.leaf_fall_time(row, _hash(ids, 5)) if n else np.zeros(0)
        a = np.radians(p.wind_direction)
        along = np.array([np.sin(a), np.cos(a)])
        across = np.array([along[1], -along[0]])
        height = np.maximum(start[:, 2] - self._ground(start[:, 0], start[:, 1]), 0.1)
        # drift per meter of fall: a skewed spread along the wind and a narrow one across it
        push = p.wind * np.exp(p.gusts * _normal(ids, 6) - 0.5 * p.gusts ** 2) + 0.10 * _normal(ids, 7)
        slip = (0.10 + 0.25 * p.wind) * _normal(ids, 8)
        drift = push[:, None] * along + slip[:, None] * across
        land = start[:, :2] + height[:, None] * drift
        lands = self._has_ground(land[:, 0], land[:, 1])
        per_meter = p.airtime / 10.0
        lies_from = lets_go + per_meter * height
        # wind and worms take the leaves a few at a time; none goes in the first days
        rate = -np.log(max(1.0 - p.thinning, 1e-3)) / 0.33
        lies_until = lies_from + 0.02 - np.log(np.maximum(1.0 - _hash(ids, 9), 1e-6)) / max(rate, 1e-6)
        lies_until = np.where(lands, lies_until, lies_from)
        return {"id": ids, "start": start, "drift": drift, "height": height, "land": land, "lands": lands,
                "lets_go": lets_go, "lies_from": lies_from, "lies_until": lies_until}

    def _choose_seen(self) -> None:
        """Pick the leaves that are shown in the air, so that at most ``airborne`` and ``swept`` are at once."""
        t, p = self.table, self.p
        per_meter = p.airtime / 10.0
        #: how far past the edge each leaf is followed; it keeps its size to the end, since a dwindling leaf turns into a speck
        self.last = p.follow * (0.35 + 0.65 * _hash(t["id"], 35))
        fall_end = np.where(t["lands"], t["lies_from"], t["lies_from"] + per_meter * self.last)
        self.fall_end = fall_end
        self.falls_seen = self._sample(t["lets_go"], fall_end, p.airborne, 11)
        # only leaves seen on their way take the stretched time; the others are down within days, so that the
        # ground fills up as fast as the crown empties
        t["lies_from"] = np.where(self.falls_seen, t["lies_from"], t["lets_go"] + UNSEEN * per_meter * t["height"])
        # a sweep: along the ground to the edge, then down. Only where there is an edge to leave by.
        a = np.radians(p.wind_direction)
        self.wind = np.array([np.sin(a), np.cos(a)])
        self.run = self._run_to_edge(t["land"]) if self.inside is not None else np.full(len(t["id"]), 9.0)
        self.reach = self._reach()
        self.sweep_end = t["lies_until"] + per_meter * (self.run + self.last)
        # only in the weeks after they land, while they are dry: later they are sodden and rot where they lie
        blown = t["lands"] & (t["lies_until"] - t["lies_from"] < 0.08)
        self.sweeps_seen = blown & self._sample(np.where(blown, t["lies_until"], 1e9), np.where(blown, self.sweep_end, 1e9), p.swept, 12)
        # and all is still by the end of the year: a few stray leaves off a bare tree read as specks
        self.sweeps_seen &= np.floor(self.sweep_end) == np.floor(t["lies_from"])

    def _sample(self, begin, end, most: int, salt: int) -> np.ndarray:
        """A fixed choice of leaves of which no more than about ``most`` are under way at once."""
        ok = begin < 1e8
        if most <= 0 or not ok.any():
            return np.zeros(len(begin), bool)
        times = np.linspace(begin[ok].min(), end[ok].max(), 400)
        under_way = np.searchsorted(np.sort(begin[ok]), times) - np.searchsorted(np.sort(end[ok]), times)
        return ok & (_hash(self.table["id"], salt) < most / max(int(under_way.max()), 1))

    def _run_to_edge(self, land: np.ndarray) -> np.ndarray:
        """Meters from each landing place downwind to the edge of the ground."""
        run = np.full(len(land), 40.0)
        for d in np.arange(40.0, 0.0, -0.25):
            q = land + d * self.wind
            run = np.where(self._has_ground(q[:, 0], q[:, 1]), run, d)
        return run

    def _reach(self) -> float:
        """Meters from the foot of the tree to the farthest ground; infinite where the ground has no edge."""
        if self.inside is None:
            return np.inf
        a, d = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False), np.arange(0.0, 200.0, 0.25))
        on = self._has_ground(self.foot[0] + d * np.sin(a), self.foot[1] + d * np.cos(a))
        return float(d[on].max()) if on.any() else 0.0

    # ------------------------------------------------------------------------- the moment
    def at(self, time: float) -> dict:
        """Every leaf that is down or on its way at ``time`` (in years, as for the tree).

        Arrays: ``position``, ``normal`` (of the blade), ``along`` (its midrib), ``scale``, ``id``,
        ``age`` (0 when it lands, 1 a third of a year later) and ``flying``.
        """
        t = self.table
        lying = np.nonzero(t["lands"] & (t["lies_from"] <= time) & (time < t["lies_until"]))[0]
        falling = np.nonzero(self.falls_seen & (t["lets_go"] <= time) & (time < self.fall_end))[0]
        swept = np.nonzero(self.sweeps_seen & (t["lies_until"] <= time) & (time < self.sweep_end))[0]
        parts = [self._lying(lying, time), self._falling(falling, time), self._sweeping(swept, time)]
        out = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        out["flying"] = np.concatenate([np.zeros(len(lying), bool), np.ones(len(falling) + len(swept), bool)])
        there = out["scale"] > 0.0
        return {k: v[there] for k, v in out.items()}

    def _rest(self, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where leaves lie, and the way their blades face."""
        t, p = self.table, self.p
        ids, x, y = t["id"][i], t["land"][i, 0], t["land"][i, 1]
        z = self._ground(x, y) + 0.008 + p.lift * _hash(ids, 21) ** 0.4
        level = np.tile(UP, (len(i), 1)) if self.sampler is None else np.asarray(self.sampler.normal_at(x, y), np.float64)
        tilt = 0.16 + 1.8 * min(p.lift, 0.15)
        normal = _unit(level + tilt * np.stack([_normal(ids, s) for s in (22, 23, 24)], axis=1))
        # a fair share lie on their faces
        return np.stack([x, y, z], axis=1), np.where(_hash(ids, 25)[:, None] < 0.45, -normal, normal)

    def _lying(self, i: np.ndarray, time: float) -> dict:
        t = self.table
        position, normal = self._rest(i)
        age = np.clip((time - t["lies_from"][i]) / 0.33, 0.0, 1.0)
        # they settle deeper into the grass as they get wet and heavy
        position[:, 2] -= 0.7 * self.p.lift * _hash(t["id"][i], 21) ** 0.4 * age
        return self._pose(i, position, normal, age, np.ones(len(i)))

    def _falling(self, i: np.ndarray, time: float) -> dict:
        t, p = self.table, self.p
        ids = t["id"][i]
        gone = (time - t["lets_go"][i]) / max(p.airtime / 10.0, 1e-9)          # meters fallen so far
        # wind is weaker near the ground, so the path steepens as it comes down
        share = np.clip(gone / t["height"][i], 0.0, None)
        carried = t["height"][i] * np.where(share < 1.0, share * (1.25 - 0.25 * share), 1.0 + 0.75 * (share - 1.0))
        position = t["start"][i].copy()
        position[:, :2] += carried[:, None] * t["drift"][i]
        rest, normal = self._rest(i)
        floor = np.where(t["lands"][i], rest[:, 2], t["start"][i, 2] - t["height"][i])
        position[:, 2] = t["start"][i, 2] + (floor - t["start"][i, 2]) * gone / t["height"][i]
        # rocking from side to side, dying out at both ends of the fall
        loose = np.clip(np.minimum(gone, (t["height"][i] - gone) * np.where(t["lands"][i], 1.0, 0.0) + np.where(t["lands"][i], 0.0, 9.0)) / 1.2, 0.0, 1.0)
        phase = 2.0 * np.pi * (gone / ROCKING + _hash(ids, 31))
        swing = loose * (0.15 + 0.30 * _hash(ids, 32))
        side = 2.0 * np.pi * _hash(ids, 33)
        position[:, 0] += swing * np.sin(phase) * np.cos(side)
        position[:, 1] += swing * np.sin(phase) * np.sin(side)
        tilt = loose * (0.5 + 0.9 * _hash(ids, 34)) * np.cos(phase)
        lean = np.stack([np.cos(side), np.sin(side), np.zeros(len(i))], axis=1)
        flip = np.where(_hash(ids, 25)[:, None] < 0.45, -1.0, 1.0)
        free = _unit(np.cos(tilt)[:, None] * UP + np.sin(tilt)[:, None] * lean) * flip
        normal = _unit(normal * (1.0 - loose)[:, None] + free * loose[:, None])
        beyond = np.linalg.norm(position[:, :2] - self.foot[:2], axis=1) - self.reach
        return self._pose(i, position, normal, np.zeros(len(i)), np.where(beyond < self.last[i], 1.0, 0.0))

    def _sweeping(self, i: np.ndarray, time: float) -> dict:
        """Leaves the wind has picked up again: low hops to the edge, then down past it."""
        t, p = self.table, self.p
        ids = t["id"][i]
        position, normal = self._rest(i)
        pace = max(p.airtime / 10.0, 1e-9)
        gone = (time - t["lies_until"][i]) / pace
        run = self.run[i]
        x = position[:, 0] + gone * self.wind[0]
        y = position[:, 1] + gone * self.wind[1]
        over = np.maximum(gone - run, 0.0)
        ground = np.where(over > 0.0, self._ground(position[:, 0] + run * self.wind[0], position[:, 1] + run * self.wind[1]), self._ground(x, y))
        hop = (0.10 + 0.55 * _hash(ids, 41)) * np.abs(np.sin(np.pi * (gone / 2.3)))
        rise = np.clip(gone / 0.8, 0.0, 1.0)
        z = ground + (position[:, 2] - self._ground(position[:, 0], position[:, 1])) + rise * hop - 0.9 * over ** 1.3
        turn = 2.0 * np.pi * gone / 3.4
        axis = np.array([self.wind[1], -self.wind[0], 0.0])
        ahead = np.array([self.wind[0], self.wind[1], 0.0])
        rolling = _unit(np.cos(turn)[:, None] * UP + np.sin(turn)[:, None] * ahead + 0.3 * _hash(ids, 42)[:, None] * axis)
        normal = _unit(normal * (1.0 - rise)[:, None] + rolling * rise[:, None])
        return self._pose(i, np.stack([x, y, z], axis=1), normal, np.full(len(i), 0.5), np.ones(len(i)))

    def _pose(self, i, position, normal, age, size) -> dict:
        ids = self.table["id"][i]
        turn = 2.0 * np.pi * _hash(ids, 51)
        flat = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(i))], axis=1)
        along = _unit(flat - (flat * normal).sum(axis=1, keepdims=True) * normal)
        scale = self.p.size * np.clip(1.0 + 0.16 * _normal(ids, 52), 0.6, 1.4) * size
        return {"position": position, "normal": normal, "along": along, "scale": scale, "id": ids, "age": age}

    # ------------------------------------------------------------------------- Blender
    def _leaf_models(self):
        """A hidden collection of single leaves, taken from the twigs of this tree and dried."""
        import bpy

        from .foliage import _to_mesh

        if self._library is not None:
            return self._library
        twigs = self.tree.twigs
        library = self._library = bpy.data.collections.new(f"{self.tree.name}_litter_leaves")
        kind = min(twigs.models)
        rng = np.random.default_rng([self.seed, 881])
        count = 0
        for twig, leaves in twigs.models[kind]:
            sizes = [np.ptp(twig["verts"][twig["leaf"] == k], axis=0).max(initial=0.0) if (twig["leaf"] == k).any() else 0.0 for k in range(len(leaves))]
            for k in np.argsort(sizes)[::-1][:12:4]:
                data = self._single(twig, int(k), self.p.curl * rng.uniform(0.3, 1.6), rng)
                obj = bpy.data.objects.new(f"{self.tree.name}_litter_{count:02d}", _to_mesh(f"{self.tree.name}_litter_{count:02d}", data, twigs.materials))
                library.objects.link(obj)
                count += 1
        return library

    @staticmethod
    def _single(twig: dict, k: int, curl: float, rng) -> dict:
        """One leaf of a twig model, laid flat (midrib along +Z, face toward +X) and then curled."""
        mine = (twig["leaf"] == k) & (twig["role"] == FOLIAGE)
        v = twig["verts"][mine]
        v = v - v.mean(axis=0)
        _, _, axes = np.linalg.svd(v, full_matrices=False)
        long, wide, thin = v @ axes[0], v @ axes[1], v @ axes[2]
        half = max(np.abs(long).max(), 1e-6)
        # margins and tip rise as the blade dries, one side more than the other
        a, b = long / half, wide / half
        lifted = 0.5 * thin + half * curl * (0.55 * b ** 2 + 0.28 * a ** 2 + 0.18 * a * b * rng.choice([-1.0, 1.0]))
        width = wide * (1.0 - 0.18 * min(curl, 1.5))
        out = np.stack([lifted, width, long], axis=1)
        out[:, 0] -= np.quantile(out[:, 0], 0.2)
        faces = mine[twig["tris"][:, 0]]
        index = np.cumsum(mine) - 1
        data = {key: twig[key][mine] for key in ("rand", "edge", "color")}
        tris = index[twig["tris"][faces]]
        if np.linalg.det(np.stack([axes[2], axes[1], axes[0]])) < 0:
            tris = tris[:, ::-1]
            data["uv"] = twig["uv"][faces][:, ::-1]
        else:
            data["uv"] = twig["uv"][faces]
        return {**data, "verts": out, "tris": tris, "mat": twig["mat"][faces]}

    def show(self, time: float, collection=None) -> dict:
        """Put the leaves of this moment in the scene, in place of those shown before."""
        import bpy

        from . import build as tbuild

        self.clear()
        now = self.at(time)
        n = len(now["id"])
        report = {"time": round(float(time), 4), "on_ground": int((~now["flying"]).sum()), "in_air": int(now["flying"].sum())}
        if n == 0:
            return {"objects": [], "report": report}
        ids = now["id"]
        points = TwigPoints(position=now["position"], forward=now["along"], up=now["normal"], scale=now["scale"], kind=np.zeros(n, np.int8),
                            light=np.full(n, 0.55), rand=_hash(ids, 61), length=np.zeros(n), node=np.zeros(n, np.int64))
        library = self._leaf_models()
        if not len(library.objects):
            # a tree whose twigs have no single leaves to shed, such as a spruce: its needles belong to the floor of the wood
            return {"objects": [], "report": {**report, "on_ground": 0, "in_air": 0}}
        obj = tbuild.twig_instancer(f"{self.tree.name}_litter", points, np.ones(n, bool), library, collection=collection)
        variant = np.minimum((_hash(ids, 62) * len(library.objects)).astype(np.int32), len(library.objects) - 1)
        obj.data.attributes["gs_variant"].data.foreach_set("value", variant)
        # they come down gold and russet and turn brown as they lie
        turned = 0.56 + 0.42 * now["age"] + 0.34 * (_hash(ids, 63) - 0.5)
        obj.data.attributes.new("gs_turned", "FLOAT", "POINT").data.foreach_set("value", turned.astype(np.float32))
        self._shown = [obj]
        return {"objects": [obj], "report": report}

    def clear(self) -> None:
        """Take the leaves out of the scene."""
        import bpy

        for obj in self._shown:
            data, groups = obj.data, [m.node_group for m in obj.modifiers if getattr(m, "node_group", None)]
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(data)
            for group in groups:
                bpy.data.node_groups.remove(group)
        self._shown = []


def branches_down(tree, time: float, sampler=None, inside=None, min_radius: float = 0.004) -> dict:
    """Dead branches that lie on the ground at ``time``, as pieces of wood: ``start``, ``end`` (n, 3) and ``radius``.

    They are those of every year of ``tree`` (a Seasons), so a branch that came down last winter is still
    there. Pieces that would lie past the edge of the ground are left out.
    """
    parts = []
    for k, year in enumerate(tree.years):
        if time - k <= 0.0:
            continue
        down = year.down(min(time - k, 1.0))
        parts.append((down["start"], down["end"], down["radius"], year.ground))
    keep_start, keep_end, keep_radius = [], [], []
    for start, end, radius, ground in parts:
        ok = radius >= min_radius
        if inside is not None:
            ok &= np.asarray(inside(end[:, 0], end[:, 1])) & np.asarray(inside(start[:, 0], start[:, 1]))
        start, end = start[ok].copy(), end[ok].copy()
        if sampler is not None:
            start[:, 2] += sampler.height_at(start[:, 0], start[:, 1]) - ground
            end[:, 2] += sampler.height_at(end[:, 0], end[:, 1]) - ground
        keep_start.append(start)
        keep_end.append(end)
        keep_radius.append(radius[ok])
    if not keep_start:
        return {"start": np.zeros((0, 3)), "end": np.zeros((0, 3)), "radius": np.zeros(0)}
    return {"start": np.concatenate(keep_start), "end": np.concatenate(keep_end), "radius": np.concatenate(keep_radius)}


def show_branches(tree, time: float, sampler=None, inside=None, collection=None, min_radius: float = 0.004):
    """A mesh object of the branches that lie on the ground at ``time`` (see :func:`branches_down`), or None."""
    import bpy

    down = branches_down(tree, time, sampler, inside, min_radius)
    n, sides = len(down["radius"]), 6
    if n == 0:
        return None
    axis = _unit(down["end"] - down["start"])
    side = _unit(np.cross(axis, np.where(np.abs(axis[:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0]))))
    other = np.cross(axis, side)
    a = 2.0 * np.pi * np.arange(sides) / sides
    ring = (side[:, None] * np.cos(a)[None, :, None] + other[:, None] * np.sin(a)[None, :, None]) * down["radius"][:, None, None]
    # pieces overlap a little so that a bent branch shows no gaps
    ends = np.stack([down["start"] - 0.5 * axis * down["radius"][:, None], down["end"] + 0.5 * axis * down["radius"][:, None]], axis=1)
    verts = (ends[:, :, None] + ring[:, None]).reshape(-1, 3)
    j = np.arange(sides)
    base = np.arange(n)[:, None] * 2 * sides
    quads = np.stack([base + j, base + (j + 1) % sides, base + sides + (j + 1) % sides, base + sides + j], axis=-1).reshape(-1, 4)
    mesh = bpy.data.meshes.new(f"{tree.name}_branches_down")
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    # the bark shader reads its place on the branch from the mesh
    rest = np.stack([np.tile(np.cos(a), 2 * n), np.tile(np.sin(a), 2 * n), np.zeros(2 * n * sides)], axis=1) * np.repeat(down["radius"], 2 * sides)[:, None]
    rest[:, 2] = np.repeat(np.stack([np.zeros(n), np.linalg.norm(down["end"] - down["start"], axis=1)], axis=1).ravel(), sides) + np.repeat(np.arange(n) * 0.37, 2 * sides)
    mesh.attributes.new("gs_rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rest.astype(np.float32).ravel())
    for key, values in (("gs_radius", down["radius"]), ("gs_age", np.full(n, 5.0)), ("gs_branch", _hash(np.arange(n), 71)), ("gs_order", np.full(n, 3.0)), ("gs_light", np.full(n, 0.6))):
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", np.repeat(values, 2 * sides).astype(np.float32))
    mesh.shade_smooth()
    if tree._bark is not None:
        mesh.materials.append(tree._bark)
    obj = bpy.data.objects.new(mesh.name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def describe() -> list[dict]:
    """The parameter table."""
    return LitterParams().describe()
