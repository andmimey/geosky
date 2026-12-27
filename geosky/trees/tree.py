"""Build trees in Blender from a spec: species preset, age, seed, overrides, season."""

from __future__ import annotations

import time

import numpy as np

from . import mesh as tmesh
from .mesh import MeshParams
from .params import TreeParams
from .sim import Environment, Stand, Tree
from .species import SPECIES


def resolve(spec: dict) -> dict:
    """Merge a tree spec with its species preset.

    Returns ``{"params": TreeParams, "mesh": MeshParams, "bark": dict, "foliage": dict, "notes": [...]}``.
    A spec may give ``species`` (a preset name), ``params`` (growth overrides), ``mesh``,
    ``bark`` and ``foliage`` (overrides or preset names for those parts).
    """
    name = spec.get("species", "generic")
    if name not in SPECIES:
        raise ValueError(f"Unknown species {name!r}. Known: {sorted(SPECIES)}")
    base = SPECIES[name]
    growth = {**base.get("params", {}), **spec.get("params", {})}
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
    return {"params": params, "mesh": mesh_params, "bark": part("bark"), "foliage": foliage,
            "notes": list(getattr(params, "notes", [])) + list(getattr(mesh_params, "notes", []))}


def grow(spec: dict, seed: int = 0, env: Environment | None = None, snapshots=None):
    """Grow the tree described by ``spec`` in the open and return ``(tree, resolved, shots)``."""
    res = resolve(spec)
    age = int(spec.get("age", SPECIES[spec.get("species", "generic")].get("age", 25)))
    tree = Tree(res["params"], seed=int(spec.get("seed", seed)), origin=_origin(spec), env=env,
                name=spec.get("name", spec.get("species", "tree")))
    tree.events = list(spec.get("events", []))
    stand = Stand([tree], env=env)
    shots = {}

    def keep(st, year):
        if snapshots and year in snapshots:
            shots[year] = tree.skeleton()

    stand.grow(age, on_year=keep if snapshots else None)
    return tree, res, shots


def grow_group(specs: list[dict], env: Environment | None = None, link_distance: float = 30.0,
               ground_at=None, sun_bias=None) -> list[tuple]:
    """Grow several trees, letting those that stand near each other compete for light.

    Trees closer together than ``link_distance`` meters are grown in one light field, so a tree
    is shaped by its neighbors: it leans away, loses the branches on the crowded side and grows
    taller. Trees of different ages are planted in different years. Returns one
    ``(tree, resolved)`` pair per spec, in the same order.
    """
    env = env or Environment()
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
    out: list = [None] * n
    for root in sorted({find(i) for i in range(n)}):
        members = [i for i in range(n) if find(i) == root]
        resolved = [resolve(specs[i]) for i in members]
        ages = [int(specs[i].get("age", SPECIES[specs[i].get("species", "generic")].get("age", 25))) for i in members]
        span = max(ages)
        trees = []
        for i, res, age in zip(members, resolved, ages):
            t = Tree(res["params"], seed=int(specs[i].get("seed", i)), origin=origins[i], planted=span - age, env=env,
                     name=specs[i].get("name", specs[i].get("species", "tree")))
            t.events = list(specs[i].get("events", []))
            trees.append(t)
        Stand(trees, env=env, sun_bias=sun_bias).grow(span)
        for i, t, res in zip(members, trees, resolved):
            out[i] = (t, res)
    return out


def _origin(spec: dict):
    pos = list(spec.get("position", (0.0, 0.0, 0.0)))
    while len(pos) < 3:
        pos.append(0.0)
    return np.asarray(pos[:3], dtype=np.float64)


def build_skeleton(sk, res: dict, name: str, seed: int = 0, season="summer", collection=None,
                   foliage: bool = True, twig_cache: dict | None = None, bark_seed: int | None = None) -> dict:
    """Create the Blender objects for one grown skeleton.

    ``bark_seed`` is the seed of the bark material. Give every tree of a scene the same one, so
    trees of one species share a material; the mesh already varies the pattern from branch to branch.
    """
    import bpy

    from . import build as tbuild

    t0 = time.time()
    data = tmesh.build_mesh(sk, res["mesh"], seed=seed)
    wood = tbuild.mesh_object(name + "_wood", data, collection=collection)
    try:
        from . import bark
        wood.data.materials.append(bark.make_material(res["bark"], seed=seed if bark_seed is None else bark_seed))
    except ImportError:
        wood.data.materials.append(_plain_material("geosky_bark_plain", (0.11, 0.085, 0.065), 0.9))
    objects = [wood]
    report = {"wood_vertices": int(len(data.verts)), "wood_triangles": data.triangle_count}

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
        pts = tmesh.twig_points(sk, side_density=twigs.get("side_density", 0.5),
                                sleeves=twigs.get("sleeve") is not None, seed=seed,
                                level=twigs.get("level", 0.5), side_angle=twigs.get("side_angle", 50.0))
        pts.scale = pts.scale * twigs.get("scale", 1.0)
        count = 0
        for kind, key_name in ((0, "end"), (1, "side"), (2, "sleeve")):
            variants = twigs.get(key_name)
            if variants is None:
                continue
            unit = twigs.get("sleeve_unit") if kind == 2 else None
            obj = tbuild.twig_instancer(f"{name}_{key_name}_twigs", pts, pts.kind == kind, variants,
                                        collection=collection, seed=seed + kind, sleeve_unit=unit)
            if obj is not None:
                objects.append(obj)
                count += int((pts.kind == kind).sum())
        report["twig_instances"] = count
    root = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(root)
    for o in objects:
        o.parent = root
    report.update(sk.metrics())
    report["build_seconds"] = round(time.time() - t0, 2)
    return {"objects": objects, "root": root, "report": report}


def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Grow and build one tree.

    Spec keys: ``species``, ``age`` (years), ``seed``, ``position`` [x, y, z], ``season``
    (spring, summer, autumn, winter), ``params`` / ``mesh`` / ``bark`` / ``foliage``
    (overrides), ``events`` (pruning), ``name``, ``foliage_on`` (false for a bare tree).
    """
    t0 = time.time()
    tree, res, _ = grow(spec, seed=seed)
    sk = tree.skeleton()
    grow_s = time.time() - t0
    season = spec.get("season", "summer")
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
