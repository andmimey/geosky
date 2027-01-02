"""What lies and grows on the floor of a wood besides its litter: fallen trunks, dead branchlets of conifers, and ferns in drifts.

:func:`lay` works out where everything is from the :class:`~geosky.ground.forest_floor.Floor` of the wood and needs no Blender;
:func:`add` draws it. Like the leaves, a thing belongs to its place on the ground and not to the camera.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ..spacing import keep_apart
from . import ferns
from .terrain_noise import fbm2

#: models of a fern and of a branchlet
FERNS, BRANCHLETS = 8, 10
KEYS = {"at", "bearing", "length", "radius", "sunk"}


def _normal(draw, n: int) -> np.ndarray:
    return np.sqrt(-2.0 * np.log(np.maximum(draw(n), 1e-7))) * np.cos(2.0 * np.pi * draw(n + 1))


def _around(views) -> list:
    """The same cameras with an eye for all sides: what stands big in the wood must not depend on the way they look."""
    return [SimpleNamespace(place=v.place, turn=np.eye(3), width=1.0, shift=(0.0, 0.0)) for v in views]


def ends(log: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where a fallen trunk begins and ends on the ground."""
    a, half, at = math.radians(log["bearing"]), 0.5 * log["length"], np.asarray(log["at"][:2], float)
    way = np.array([math.sin(a), math.cos(a)])
    return at - half * way, at + half * way


def gap(log: dict, xy: np.ndarray) -> np.ndarray:
    """Distance of places (N, 2) from the middle line of a fallen trunk."""
    a, b = ends(log)
    t = np.clip(((xy - a) @ (b - a)) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0)
    return np.linalg.norm(xy - a - t[:, None] * (b - a), axis=1)


def weathered(verts: np.ndarray, line: np.ndarray, radius: np.ndarray, seed: int) -> np.ndarray:
    """The points of a fallen trunk, meshed as a smooth one along ``line`` (k, 3), as one looks that broke off and has lain a while: uneven, and splintered at both ends."""
    a, b = line[0], line[-1]
    long = float(np.linalg.norm(b - a))
    way = (b - a) / long
    side = np.cross(way, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, way)
    s = (verts - a) @ way
    t = np.linspace(0.0, 1.0, len(line))
    middle = np.column_stack([np.interp(np.clip(s / long, 0.0, 1.0), t, line[:, n]) for n in range(3)])
    out = verts - middle - ((verts - middle) @ way)[:, None] * way
    u, v, r = out @ side, out @ up, np.interp(np.clip(s / long, 0.0, 1.0), t, radius)
    away = np.maximum(np.hypot(u, v), 1e-6)
    lumps = fbm2(s / (2.2 * r.mean()) + 1.3 * u / away, 1.3 * v / away + 0.7 * u / away, seed, 3)
    verts = verts + out * (0.30 * lumps)[:, None]
    # the grain breaks at every length: splinters that stand out of a hollow end
    torn = np.abs(fbm2(3.1 * u / r, 3.1 * v / r, seed + 1, 3)) * 2.2 + 0.5 * np.clip(1.0 - away / r, 0.0, 1.0)
    ends_ = np.where(s < 0.3 * r, 1.0, np.where(s > long - 0.3 * r, -1.0, 0.0))
    return verts + (ends_ * torn * 1.1 * r)[:, None] * way


def drifts(x, y, share: float, seed: int) -> np.ndarray:
    """True in the drifts that cover ``share`` of the ground: patches some ten meters across with ragged edges."""
    if share >= 1.0:
        return np.ones(np.shape(x), bool)
    grid = np.random.default_rng([seed, 3]).uniform(-400.0, 400.0, (4000, 2))

    def value(u, v):
        return fbm2(u / 11.0, v / 11.0, seed + 41, 3)
    return value(x, y) > np.quantile(value(*grid.T), 1.0 - share)


def lay(floor, views) -> dict:
    """Where everything lies: ``logs`` as dicts like those of ``fallen``, and ``branchlets`` and ``ferns`` as dicts of arrays with ``x``, ``y``, ``size`` and ``draw(n)``,
    random numbers that belong to the places."""
    from .floor_build import _free

    p, out = floor.params, {}
    logs = [{"bearing": 0.0, "length": p.log_length, "radius": p.log_radius, "sunk": 0.2, **e} for e in p.fallen]
    for log in logs:
        if "at" not in log or set(log) - KEYS:
            raise ValueError(f"floor.fallen: each needs \"at\": [x, y] and may have {', '.join(sorted(KEYS - {'at'}))}; got {sorted(log)}")
    if p.logs > 0.0 and views:
        got = floor.scatter(_around(views), p.logs / 10000.0, 60.0, 500, lambda x, y: np.ones(len(x)) * (floor.within(x, y) > 0.0))
        draw = got["number"]
        size = np.clip(np.exp(0.35 * _normal(draw, 1)), 0.4, 2.2)
        length = p.log_length * np.clip(1.0 + 0.3 * _normal(draw, 3), 0.4, 1.8) * np.sqrt(size)
        rows = zip(np.column_stack([got["x"], got["y"]]).tolist(), (360.0 * draw(5)).tolist(), length.tolist(), (p.log_radius * size).tolist(), (0.05 + 0.35 * draw(6)).tolist())
        for at, turn, long, thick, sunk in rows:
            log = {"at": at, "bearing": turn, "length": long, "radius": thick, "sunk": sunk}
            if _lies_free(log, floor, views):
                logs.append(log)
    out["logs"] = logs

    def strewn(each, reach, salt, share, spare):
        got = floor.scatter(views, each, reach, salt, share) if each > 0.0 and views else None
        if got is None:
            return {"x": np.zeros(0), "y": np.zeros(0), "draw": lambda n: np.zeros(0)}
        keep = _free(floor, got["x"], got["y"], spare) & (floor.within(got["x"], got["y"]) > 0.3)
        for log in logs:
            keep &= gap(log, np.column_stack([got["x"], got["y"]])) > 0.8 * log["radius"]
        return {"x": got["x"][keep], "y": got["y"][keep], "draw": lambda n: got["number"](n)[keep]}

    def litter(x, y):
        made = floor.at(x, y, 0.2)
        return np.clip(1.15 * made.litter, 0.15, 1.0) * (1.0 - 0.6 * made.moss)

    out["branchlets"] = strewn(p.branchlets, 0.55 * p.reach, 520, litter, 0.02)
    out["branchlets"]["size"] = 0.6 + 0.9 * out["branchlets"]["draw"](1)
    found = strewn(p.ferns, 2.2 * p.reach, 540, lambda x, y: drifts(x, y, p.fern_drifts, floor.seed) * (1.0 - 0.9 * floor.at(x, y, 0.2).earth), 0.3)
    size = p.fern_size * np.clip(1.0 + 0.24 * _normal(found["draw"], 1), 0.45, 1.55) if found["x"].size else np.zeros(0)
    apart = keep_apart(np.column_stack([found["x"], found["y"]]), 0.6 * size) if size.size else np.zeros(0, bool)
    out["ferns"] = {"x": found["x"][apart], "y": found["y"][apart], "size": size[apart], "draw": lambda n: found["draw"](n)[apart]}
    return out


def _lies_free(log: dict, floor, views) -> bool:
    """False for a trunk that would lie through a standing one or a stone, in water, over a camera or out of the wood."""
    a, b = ends(log)
    line = a + np.linspace(0.0, 1.0, 9)[:, None] * (b - a)
    for t in floor.trunks:
        if gap(log, np.array([[t.x, t.y]]))[0] < t.radius + 1.1 * log["radius"]:
            return False
    if any(gap(log, np.asarray(v.place[:2], float)[None])[0] < log["radius"] + 2.0 for v in views):
        return False
    return bool((floor.within(line[:, 0], line[:, 1]) > 0.0).all() and (floor.ground is None or not np.any(floor.ground.under_water(line[:, 0], line[:, 1]))))


# ------------------------------------------------------------------------------------------ Blender

def add(floor, views, top, seed: int, collection) -> dict:
    """Draw it all. ``top`` has the height and the slope of the finished floor. Returns how many there are of each."""
    p = floor.params
    if not (p.logs > 0.0 or p.fallen or p.branchlets > 0.0 or p.ferns > 0.0):
        return {}
    laid = lay(floor, views)
    if laid["logs"]:
        _logs(floor, laid["logs"], top, seed, collection)
    if laid["branchlets"]["x"].size:
        _branchlets(floor, laid["branchlets"], top, seed, collection)
    if laid["ferns"]["x"].size:
        _ferns(floor, laid["ferns"], top, seed, collection)
    return {"logs": len(laid["logs"]), "branchlets": int(laid["branchlets"]["x"].size), "ferns": int(laid["ferns"]["x"].size)}


def _hex(color) -> str:
    return "#" + "".join(f"{round(255 * (12.92 * c if c < 0.0031308 else 1.055 * min(c, 1.0) ** (1 / 2.4) - 0.055)):02x}" for c in color)


def _branchlets(floor, at: dict, top, seed: int, collection) -> None:
    """Shed branchlets with their dead needles, flat on the litter and across each other."""
    from ..trees import foliage
    from .floor_build import _strewn
    from .forest_floor import colors_of, is_conifer

    p, x, y, draw = floor.params, at["x"], at["y"], at["draw"]
    kinds = [k for k in floor.kinds() if is_conifer(k)] or ["norway_spruce"]
    fresh, old = colors_of(kinds[0])
    brown = (0.5 * fresh.mean(axis=0) + 0.5 * old.mean(axis=0)) * (1.0 - 0.45 * p.wet)
    made = foliage.make_twigs({"preset": "fir", "sprays": 0.0, "leaf_color": _hex(brown), "underside_color": _hex(brown), "stem_color": "#4f3b2c", "detail": "medium", "variants": BRANCHLETS,
                               "twig_length": 0.13, "side_shoots": 3, "side_forks": 0, "needle_length": 0.013, "needle_width": 0.0016, "needles_per_cm": 11.0, "comb": 0.9,
                               "translucency": 0.05, "gloss": 0.1, "color_variation": 1.4}, seed=seed + 7)["end"]
    a = 2.0 * np.pi * draw(2)
    up = top.up(x, y) + 0.25 * np.column_stack([_normal(draw, 3), _normal(draw, 5), np.zeros(len(x))])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    along = np.column_stack([np.cos(a), np.sin(a), 0.03 + 0.08 * _normal(draw, 7)])
    along -= up * np.einsum("ij,ij->i", along, up)[:, None]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    points = np.column_stack([x, y, top.height(x, y) + 0.004 + 0.018 * draw(9)])
    # a twig points along its Z and has its upper side toward X
    _strewn("fallen_branchlets", points, np.stack([up, np.cross(along, up), along], axis=2), at["size"], (BRANCHLETS * draw(10)).astype(int), draw(11), made, collection,
            {"gs_light": np.full(len(x), 0.6)})


def _logs(floor, logs: list, top, seed: int, collection) -> None:
    """Fallen trunks, meshed as standing ones are, so that the bark runs along them."""
    from ..trees import bark, build, mesh as tmesh
    from ..trees.sim import Skeleton
    from ..trees.species import SPECIES
    from ..trees.topology import Topology

    p = floor.params
    of = next((SPECIES[k]["bark"] for k in floor.kinds() if k in SPECIES), "generic")
    of = {"preset": of} if isinstance(of, str) else dict(of)
    material = bark.make_material({**of, "moss": min(0.25 + 0.75 * p.moss, 1.0), "lichen": 0.3, "damp": 0.35 + 0.5 * p.wet}, seed=seed + 19)
    for n, log in enumerate(logs):
        rng = np.random.default_rng([seed, 5, n])
        a, b = ends(log)
        k = max(int(log["length"] / 0.35), 6)
        t = np.linspace(0.0, 1.0, k)
        way = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        line = a + t[:, None] * (b - a) + 0.35 * np.cumsum(rng.normal(0, 0.02, k))[:, None] * np.array([way[1], -way[0]])
        r = log["radius"] * (1.0 - 0.35 * t) * (1.0 + 0.05 * np.cumsum(rng.normal(0, 0.25, k)) / math.sqrt(k))
        level = np.polyval(np.polyfit(t, top.height(line[:, 0], line[:, 1], 0.2), 1), t)          # it is stiff and rests on the ground as a whole
        pos = np.column_stack([line, level + r * (1.0 - 2.0 * log["sunk"])])
        parent, main = np.arange(k) - 1, np.append(np.arange(1, k), -1)
        topo, heading = Topology(parent, main), np.gradient(pos, axis=0)
        sk = Skeleton(pos=pos, parent=parent, main=main, radius=r, birth=np.zeros(k, int), tip=np.zeros(k, np.int8), light=np.full(k, 0.3), vigor=np.ones(k),
                      heading=heading / np.linalg.norm(heading, axis=1, keepdims=True), age=150, year=150, origin=pos[0].copy(), uid=np.arange(k) + 100000 * (n + 1),
                      **{q: getattr(topo, q) for q in ("order", "head", "index", "is_main", "depth", "child_count")})
        data = tmesh.build_mesh(sk, tmesh.MeshParams(trunk_sides=40, flare=1.0, flare_lobes=0, bury=0.0, bends=2), seed=seed + 101 * n)
        data.verts = weathered(data.verts.astype(float), pos, r, seed + 31 * n).astype(np.float32)
        build.mesh_object(f"fallen_trunk_{n}", data, collection=collection).data.materials.append(material)


def _ferns(floor, at: dict, top, seed: int, collection) -> None:
    import bpy

    from ..trees import build, mesh as tmesh
    from .floor_build import _strewn

    x, y, draw = at["x"], at["y"], at["draw"]
    library = build.hidden_collection("fern_models")
    materials = [_fern_material("fern_green", False), _fern_material("fern_dead", True)]
    for i in range(FERNS):
        f = ferns.fern(np.random.default_rng([seed, 9, i]))
        n = len(f["tris"])
        obj = build.mesh_object(f"fern_{i}", tmesh.MeshData(f["verts"].astype(np.float32), f["tris"].ravel(), np.arange(n) * 3, np.full(n, 3), None, {"fern_color": f["color"]}), collection=library, smooth=False)
        for m in materials:
            obj.data.materials.append(m)
        obj.data.polygons.foreach_set("material_index", np.asarray(f["kind"], np.int32))
    up = 0.5 * top.up(x, y, 0.3) + np.column_stack([0.10 * _normal(draw, 3), 0.10 * _normal(draw, 5), np.full(len(x), 0.5)])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    from .floor_build import _frames
    _strewn("ferns", np.column_stack([x, y, top.height(x, y, 0.1) - 0.01]), _frames(up, 2.0 * np.pi * draw(7)), at["size"], (FERNS * draw(8)).astype(int), draw(9), library, collection)
    bpy.context.view_layer.update()


def _fern_material(name: str, dead: bool):
    import bpy

    from .. import leaf_optics
    from .terrain_nodes import Graph

    g = Graph(bpy.data.materials.new(name))
    color = g.node("ShaderNodeAttribute", attribute_name="fern_color").outputs["Vector"]
    own = g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="gs_rand").outputs["Fac"]
    color = g.vector("SCALE", color, scale=g.add(0.78, g.mul(own, 0.44)))
    g.output(leaf_optics.dried(g.material, color, color, 0.0, 0.7) if dead else leaf_optics.tissue(g.material, leaf_optics.LEAF, color, ferns.LIVING, 0.42))
    return g.material
