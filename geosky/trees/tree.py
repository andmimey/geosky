"""Build trees in Blender from a spec: species preset, age, seed, overrides, season.

The season is one of the words spring, summer, autumn and winter, or a time of year as a number: 0
is the first of January (in the north), 0.25 the start of April, 0.5 the start of July. A word puts the
whole tree in one state. With a number the tree follows its calendar (phenology.py): its shoots are
as long as they have grown by that day, and each twig opens, turns and drops its leaves in its own
time. :class:`Seasons` keeps one grown tree and shows it at any number of such times, for a time lapse.
"""

from __future__ import annotations

import os
from time import time as clock

import numpy as np

from . import crowded, far, foliage as leaves, keep as keeping, mesh as tmesh, species as kinds, sprays
from .leaf_year import Crown, season_at
from .mesh import MeshParams
from .old_age import share
from .params import TreeParams
from .phenology import Year, calendar_for
from .sim import Environment, Stand, Tree


def resolve(spec: dict) -> dict:
    """Merge a tree spec with its species preset.

    Returns ``{"params": TreeParams, "mesh": MeshParams, "bark": dict, "foliage": dict, "notes": [...]}``.
    A spec may give ``species`` (a preset name, or the path of a JSON file with a species of your
    own), ``grown_in`` ("forest" for a tree that came up among others, see crowded.py), ``params`` (growth overrides), ``stages`` (growth overrides from a given age on), ``mesh``,
    ``bark`` and ``foliage`` (overrides or preset names for those parts).
    """
    base = kinds.get(spec.get("species", "generic"))
    growth = crowded.apply(spec, base.get("params", {}), _age(spec))
    if spec.get("stages"):
        growth["stages"] = [*growth.get("stages", []), *spec["stages"]]
    params = TreeParams.from_dict(growth)
    mesh_params = MeshParams.from_dict({**base.get("mesh", {}), **spec.get("mesh", {})})

    def part(key):
        b, s = base.get(key, {}), spec.get(key, {})
        b = {"preset": b} if isinstance(b, str) else dict(b)
        s = {"preset": s} if isinstance(s, str) else dict(s)
        return {**b, **s}

    foliage = part("foliage")
    # a twig starts as thick as the shoot tip it sits on, so there is no step where they join
    foliage.setdefault("twig_radius", params.tip_radius)
    old = np.ceil(4.0 * share(_age(spec), params.full_grown)) / 4.0       # in steps, so that trees of like age share their twigs
    if old > 0.0:
        foliage.setdefault("sun_leaves", round(float(0.7 * old), 3))
        if leaves._resolve(foliage)[1].leaf_type not in leaves.NEEDLE_TYPES:
            foliage.setdefault("short_shoots", round(float(0.3 * old), 3))       # old wood lives on short shoots, and looks bare without
        late = (float(spec["season"]) - 0.57) / 0.1 if is_date(spec.get("season")) else 0.0
        if late > 0.0:
            foliage.setdefault("worn_leaves", round(float(0.1 * min(late, 1.0) * old), 3))
    return {"params": params, "mesh": mesh_params, "bark": part("bark"), "foliage": foliage,
            "notes": list(getattr(params, "notes", [])) + list(getattr(mesh_params, "notes", []))}


def grow(spec: dict, seed: int = 0, env: Environment | None = None, snapshots=None):
    """Grow the tree described by ``spec`` in the open and return ``(tree, resolved, shots)``."""
    res = resolve(spec)
    age = _age(spec)
    tree = Tree(res["params"], seed=int(spec.get("seed", seed)), origin=_origin(spec), env=env,
                name=spec.get("name", kinds.title(spec.get("species", "tree"))))
    tree.events = list(spec.get("events", []))
    stand = Stand([tree], env=env)
    shots = {}

    def keep(st, year):
        if snapshots and year in snapshots:
            shots[year] = tree.skeleton()

    stand.grow(age, on_year=keep if snapshots else None)
    return tree, res, shots


def grow_group(specs: list[dict], env: Environment | None = None, link_distance: float = 30.0,
               ground_at=None, sun_bias=None, keep: str | None = None) -> list[tuple]:
    """Grow several trees, letting those that stand near each other compete for light.

    Trees closer together than ``link_distance`` meters are grown in one light field, so a tree
    is shaped by its neighbors: it leans away, loses the branches on the crowded side and grows
    taller. Trees of different ages are planted in different years. Returns one
    ``(tree, resolved)`` pair per spec, in the same order. When any spec gives its ``season`` as a
    number, every tree also keeps its skeleton from the start of its last year as ``tree.before``.
    ``keep`` names a folder that grown trees are kept in and read from (see keep.py); without it the
    environment variable ``GEOSKY_TREES`` does. What comes back then stands in for the trees.
    """
    env, store = env or Environment(), keeping.folder(keep)
    if ground_at is not None and env.ground_at is None:
        store = None          # the trees stand at heights that their surroundings know nothing of
    n = len(specs)
    group = list(range(n))

    def find(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    origins = []
    for spec in specs:
        o = _origin(spec)
        if ground_at is not None and len(spec.get("position", ())) < 3:
            o[2] = float(ground_at(o[0], o[1]))
        origins.append(o)
    for i in range(n):
        for j in range(i):
            if specs[i].get("alone") or specs[j].get("alone"):
                continue
            if np.linalg.norm(origins[i][:2] - origins[j][:2]) < link_distance:
                group[find(i)] = find(j)
    by_date = any(is_date(spec.get("season")) for spec in specs)
    out: list = [None] * n
    for root in sorted({find(i) for i in range(n)}):
        members = [i for i in range(n) if find(i) == root]
        resolved = [resolve(specs[i]) for i in members]
        ages = [_age(specs[i]) for i in members]
        span = max(ages)
        trees = []
        for i, res, age in zip(members, resolved, ages):
            t = Tree(res["params"], seed=int(specs[i].get("seed", i)), origin=origins[i], planted=span - age, env=env,
                     name=specs[i].get("name", kinds.title(specs[i].get("species", "tree"))))
            t.events = list(specs[i].get("events", []))
            trees.append(t)
        kept = None
        if store:
            name = keeping.name(trees, env, span, by_date, sun_bias)
            kept = os.path.join(store, name) if name else None
            found = keeping.read(kept, trees) if kept else None
            if found:
                for i, t, res in zip(members, found, resolved):
                    out[i] = (t, res)
                continue
        stand = Stand(trees, env=env, sun_bias=sun_bias)
        if by_date:
            # a tree shown part way through its last year needs to know how it began that year
            stand.grow(max(span - 1, 0))
            for t in trees:
                t.before = t.skeleton()
            stand.grow(min(span, 1))
        else:
            stand.grow(span)
        if kept:
            # read back at once, so that the first build is the same to the last bit as those that follow
            keeping.write(kept, trees)
            trees = keeping.read(kept, trees) or trees
        for i, t, res in zip(members, trees, resolved):
            out[i] = (t, res)
    return out


def _age(spec: dict) -> int:
    """The age a spec asks for, or the age its species is best shown at."""
    return int(spec.get("age", kinds.get(spec.get("species", "generic")).get("age", 25)))


def _origin(spec: dict):
    pos = list(spec.get("position", (0.0, 0.0, 0.0)))
    while len(pos) < 3:
        pos.append(0.0)
    return np.asarray(pos[:3], dtype=np.float64)


def is_date(season) -> bool:
    """True for a season given as a time of year (a number) and not as a word."""
    return isinstance(season, (int, float)) and not isinstance(season, bool)


def build_skeleton(sk, res: dict, name: str, seed: int = 0, season="summer", collection=None,
                   foliage: bool = True, twig_cache: dict | None = None, bark_seed: int | None = None,
                   before=None) -> dict:
    """Create the Blender objects for one grown skeleton.

    ``bark_seed`` is the seed of the bark material. Give every tree of a scene the same one, so
    trees of one species share a material; the mesh already varies the pattern from branch to branch.
    ``season`` is a word or a time of year from 0 to 1. A time needs ``before``, the skeleton of the same
    tree one year earlier (``grow_group`` keeps it as ``tree.before``).
    """
    if is_date(season):
        if before is None:
            raise ValueError("season as a number needs the tree's skeleton from a year earlier: pass before=tree.before")
        year = Year(before, sk, calendar_for(res["params"]))
        return Seasons.of([year], res, name, seed=seed, bark_seed=bark_seed, foliage=foliage, twig_cache=twig_cache).show(season, collection)
    t0 = clock()
    if res["mesh"].shed > 0.0:
        sk = sk.part(~tmesh.bare_twigs(sk, res["mesh"].shed, res["mesh"].shed_wood))
    objects, report = [], {}
    wood = _wood(sk, res, name, seed, _bark(res, seed if bark_seed is None else bark_seed), collection, report)
    objects.append(wood)

    twigs = None
    if foliage:
        key = (repr(sorted(res["foliage"].items())), str(season))
        if twig_cache is not None and key in twig_cache:
            twigs = twig_cache[key]
        else:
            try:
                from . import foliage as fol
                twigs = fol.make_twigs(res["foliage"], seed=seed, season=season)
            except ImportError:
                twigs = None
            if twig_cache is not None:
                twig_cache[key] = twigs
    if twigs:
        from . import build as tbuild
        pts = tmesh.twig_points(sk, side_density=twigs.get("side_density", 0.5),
                                sleeves=twigs.get("sleeve_unit") is not None, seed=seed,
                                level=twigs.get("level", 0.5), side_angle=twigs.get("side_angle", 50.0),
                                phyllotaxis=res["params"].phyllotaxis,
                                short_shoots=twigs.get("short_shoots", 0.0), short_shoot_wood=twigs.get("short_shoot_wood", 0.012))
        pts.scale = pts.scale * twigs.get("scale", 1.0)
        kind_of, shade = twigs.get("params"), None
        if kind_of is not None and twigs.get("sleeve_unit") and (kind_of.sprays > 0.0 or kind_of.detail == "far"):
            pts = sprays.add(pts, sk, kind_of, seed)
            shade = sprays.shades(pts, sk, kind_of, seed)
        if twigs.get("far") is not None:
            objects.append(_far(name, pts, twigs["far"], kind_of, seed, shade, collection, report))
            return _finish(sk, objects, name, report, collection, t0)
        count = 0
        for kind, key_name in ((0, "end"), (1, "side"), (2, "sleeve"), (sprays.SPRAY, "spray")):
            variants = twigs.get(key_name)
            if variants is None:
                continue
            unit = twigs.get("sleeve_unit") if kind == 2 else None
            obj = tbuild.twig_instancer(f"{name}_{key_name}_twigs", pts, pts.kind == kind, variants,
                                        collection=collection, seed=seed + kind, sleeve_unit=unit, extra=shade)
            if obj is not None:
                objects.append(obj)
                count += int((pts.kind == kind).sum())
        report["twig_instances"] = count
    return _finish(sk, objects, name, report, collection, t0)


def _bark(res: dict, seed: int):
    try:
        from . import bark
        return bark.make_material(res["bark"], seed=seed)
    except ImportError:
        return _plain_material("geosky_bark_plain", (0.11, 0.085, 0.065), 0.9)


def _wood(sk, res: dict, name: str, seed: int, material, collection, report: dict):
    """The mesh object of trunk and branches. Adds its size to ``report``."""
    from . import build as tbuild

    data = tmesh.build_mesh(sk, res["mesh"], seed=seed)
    wood = tbuild.mesh_object(name + "_wood", data, collection=collection)
    wood.data.materials.append(material)
    report.update(wood_vertices=int(len(data.verts)), wood_triangles=data.triangle_count)
    return wood


def _far(name: str, points, how: dict, params, seed: int, shade, collection, report: dict):
    """All twigs of a tree as one mesh of plain blades (see far.py)."""
    from . import build as tbuild

    data = far.sprays(points, params, seed, shade, how["share"]) if how["models"] is None else far.leaves(points, how["models"], seed)
    obj = tbuild.mesh_object(name + "_foliage", data, collection=collection, smooth=False, uv_name="leaf_uv")
    obj.data.materials.append(how["material"])
    report["blades"] = len(data.loop_start)
    return obj


def _finish(sk, objects: list, name: str, report: dict, collection, started: float) -> dict:
    """Put the parts of a tree under one root object and complete its report."""
    import bpy

    root = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(root)
    for o in objects:
        o.parent = root
    report.update(sk.metrics())
    report["build_seconds"] = round(clock() - started, 2)
    return {"objects": objects, "root": root, "report": report}


class Seasons:
    """One grown tree that can be shown at any time in the last years of its life.

    ``spec`` is a tree spec as for :func:`build`; its ``age`` is reached in the first of ``years`` growing
    seasons. ``show(time)`` replaces the tree in the scene with the tree at ``time``, counted in years from
    the first of January of that first season: with ``years=2``, 0.8 is late October and 1.4 is the end of
    the following May. Twigs, bark and branches keep their identity from one time to the next, so the
    pictures of a sequence follow each other without a jump, also across the new year.
    """

    def __init__(self, spec: dict, seed: int = 0, env: Environment | None = None, years: int = 1):
        res = resolve(spec)
        seed = int(spec.get("seed", seed))
        age = _age(spec)
        tree = Tree(res["params"], seed=seed, origin=_origin(spec), env=env, name=spec.get("name", spec.get("species", "tree")))
        tree.events = list(spec.get("events", []))
        stand = Stand([tree], env=env)
        stand.grow(max(age - 1, 0))
        shots = [tree.skeleton()]
        for _ in range(max(int(years), 1)):
            stand.grow(1)
            shots.append(tree.skeleton())
        cal = calendar_for(res["params"])
        self._set([Year(a, b, cal) for a, b in zip(shots[:-1], shots[1:])], res, tree.name, seed, None,
                  spec.get("foliage_on", True), None)

    @classmethod
    def of(cls, years: list, res: dict, name: str, seed: int = 0, bark_seed: int | None = None, foliage: bool = True,
           twig_cache: dict | None = None, earlier=None) -> "Seasons":
        """The same from :class:`~geosky.trees.phenology.Year` objects that follow each other. ``earlier`` is what
        :func:`~geosky.trees.leaf_year.follow` made of the years before them, if there were any."""
        self = cls.__new__(cls)
        self._set(years, res, name, seed, bark_seed, foliage, twig_cache, earlier)
        return self

    def _set(self, years, res, name, seed, bark_seed, foliage, twig_cache, earlier=None) -> None:
        from .foliage import YearTwigs

        self.years, self.res, self.name, self.seed = years, res, name, seed
        self.bark_seed = seed if bark_seed is None else bark_seed
        self.twigs, self.crowns, self._bark, self._shown = None, [], None, None
        key = (repr(sorted(res["foliage"].items())), "year")
        if foliage:
            self.twigs = (twig_cache or {}).get(key) or YearTwigs(res["foliage"], seed=seed)
            if twig_cache is not None:
                twig_cache[key] = self.twigs
        placement = {**(self.twigs.placement if self.twigs else {}), "phyllotaxis": res["params"].phyllotaxis,
                     "shed": res["mesh"].shed, "shed_wood": res["mesh"].shed_wood, "wither": res["mesh"].wither}
        for year in years:
            self.crowns.append(Crown(year, placement, evergreen=bool(self.twigs and self.twigs.p.evergreen),
                                     previous=self.crowns[-1] if self.crowns else earlier, seed=seed))

    def when(self, time: float) -> tuple[Crown, float]:
        """The year (as a Crown) that ``time`` falls in, and the time within it."""
        k = int(np.clip(np.floor(time), 0, len(self.years) - 1))
        return self.crowns[k], float(np.clip(time - k, 0.0, 1.0))

    def show(self, time: float, collection=None, keep_twigs=None) -> dict:
        """Put the tree as it is at ``time`` in the scene, in place of the one shown before.

        If given, ``keep_twigs(points)`` chooses which twigs to draw, leaving the wood alone.
        """
        started = clock()
        crown, t = self.when(time)
        self.clear()
        sk, points, rows, state = crown.at(t)
        if keep_twigs is not None:
            keep = keep_twigs(points)
            points, rows = points.part(keep), rows[keep]
            state = {k: v[keep] for k, v in state.items()}
        if self._bark is None:
            self._bark = _bark(self.res, self.bark_seed)
        word = season_at(crown.cal, t)
        report = {"time": round(float(time), 4), "season": word}
        objects = [_wood(sk, self.res, self.name, self.seed, self._bark, collection, report)]
        if self.twigs is not None:
            shade = sprays.shades(points, sk, self.twigs.p, self.seed) if crown.sprays is not None else None
            objects += self.twigs.place(self.name, points, crown.key[rows], state, word, collection, shade)
            report["twig_instances"] = len(points)
            report["leaves"] = {k: round(float(v.mean()), 3) for k, v in state.items()}
        self._shown = _finish(sk, objects, self.name, report, collection, started)
        self._shown["skeleton"] = sk
        return self._shown

    def clear(self) -> None:
        """Take the tree out of the scene, with the data only it used."""
        import bpy

        if self._shown is None:
            return
        for obj in self._shown["objects"]:
            data, groups = obj.data, [m.node_group for m in obj.modifiers if getattr(m, "node_group", None)]
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(data)
            for group in groups:
                libraries = [n.inputs["Collection"].default_value for n in group.nodes if n.bl_idname == "GeometryNodeCollectionInfo"]
                bpy.data.node_groups.remove(group)
                for library in libraries:
                    bpy.data.collections.remove(library)
        bpy.data.objects.remove(self._shown["root"])
        self._shown = None


def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Grow and build one tree.

    Spec keys: ``species``, ``age`` (years), ``seed``, ``position`` [x, y, z], ``season``
    (spring, summer, autumn, winter, or a time of year from 0 to 1), ``params`` / ``mesh`` / ``bark`` / ``foliage``
    (overrides), ``events`` (pruning), ``name``, ``foliage_on`` (false for a bare tree).
    """
    t0 = clock()
    season = spec.get("season", "summer")
    if is_date(season):
        tree = Seasons(spec, seed=seed)
        grow_s = clock() - t0
        out = tree.show(season, collection)
        out["report"].update(grow_seconds=round(grow_s, 2), species=spec.get("species", "generic"), notes=tree.res["notes"])
        return out
    tree, res, _ = grow(spec, seed=seed)
    sk = tree.skeleton()
    grow_s = clock() - t0
    out = build_skeleton(sk, res, spec.get("name", spec.get("species", "tree")), seed=int(spec.get("seed", seed)),
                         season=season, collection=collection, foliage=spec.get("foliage_on", True))
    out["report"]["grow_seconds"] = round(grow_s, 2)
    out["report"]["species"] = spec.get("species", "generic")
    out["report"]["notes"] = res["notes"]
    out["skeleton"] = sk
    return out


def _plain_material(name: str, color, roughness: float):
    import bpy

    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat
