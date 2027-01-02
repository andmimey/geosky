"""Plants of every form into Blender: objects from surfaces and scattered pieces, on the ground, as fine as the cameras need."""

from __future__ import annotations

import hashlib
import time

import bpy
import numpy as np

from ..trees.build import _euler_xyz, _instancer_nodes, hidden_collection, mesh_object
from ..trees.foliage import _to_mesh
from ..trees.mesh import MeshData
from . import breeze, materials, scatter, species, stand as stands
from .forms import Moment, Place
from .parts import Eyes, Model, Scatter, Surface
from .support import Supports
from .waterside import Waters


def eyes_of(cameras, resolution) -> Eyes | None:
    """Where the scene's cameras are and how fine they see. ``cameras`` are Blender objects."""
    if not cameras:
        return None
    longest = max(int(v) for v in resolution)
    points = np.array([list(c.matrix_world.translation) if c.matrix_world.translation.length else list(c.location) for c in cameras], float)
    return Eyes(points, np.array([c.data.sensor_width / c.data.lens / longest for c in cameras]))


class Plant:
    """One plant of a spec in the scene. It is grown once and may be drawn again when the cameras are known. ``beside`` are surfaces
    to draw with it, such as the wall it is on."""

    def __init__(self, entry: dict, place: Place, collection, beside: list | None = None, found: dict | None = None):
        found = found or species.resolve(entry)
        self.entry, self.place, self.notes = entry, place, list(found["notes"])
        self.name, self.params, self.collection = entry["name"], found["params"], collection
        self.moment = Moment(found["age"], float(entry["season"]))
        self.kind = species.title(entry["species"])
        self.body = found["module"].grow(found["params"], self.moment, int(entry["seed"]), place)
        self.root = bpy.data.objects.new(self.name, None)
        self.root.location = tuple(place.origin)
        self.root.empty_display_size = 0.2
        collection.objects.link(self.root)
        self.objects: list = []
        self.copies: list = []                                            # Blender's instances of it, where a spec asks for copies
        self.beside = beside or []
        on = {"on": entry["on"] if isinstance(entry["on"], str) else "wall"} if place.on is not None else {}
        self.report = {"species": self.kind, "form": found["form"], **on, "age_years": round(self.moment.age, 2), "position": [round(float(v), 2) for v in place.origin],
                       **self.body.facts(), "notes": self.notes}

    def draw(self, eyes: Eyes | None = None) -> None:
        """Make the meshes, as fine as ``eyes`` see them. Objects stay the same ones when a plant is drawn again."""
        start = time.perf_counter()
        if eyes is None:
            eyes = Eyes.filling(*self.body.bounds(), pixels=250.0)
        else:
            eyes = eyes.seen_from_copies([(c.location, c.rotation_euler[2], c.scale[0]) for c in self.copies], self.place.origin)
        parts = self.body.parts(eyes) + self.beside
        old = {o["geosky_part"]: o for o in self.objects}
        for part in parts:
            made = _scatter(f"{self.name}_{part.name}", part, self.params, self.kind, self.collection) if isinstance(part, Scatter) \
                else _surface(f"{self.name}_{part.name}", part, self.params, self.kind, self.collection)
            before = old.pop(part.name, None)
            if before is None:
                made["geosky_part"] = part.name
                made.parent = self.root
                for coll in list(made.users_collection):
                    coll.objects.unlink(made)
                for coll in self.root.users_collection:
                    coll.objects.link(made)
                self.objects.append(made)
            else:
                stale = before.data
                before.data = made.data
                for modifier in made.modifiers:
                    (before.modifiers.get(modifier.name) or before.modifiers.new(modifier.name, "NODES")).node_group = modifier.node_group
                bpy.data.objects.remove(made)
                bpy.data.meshes.remove(stale)
        for obj in old.values():  # nothing of it is to be seen from there
            stale, obj.data = obj.data, bpy.data.meshes.new(obj.name)
            bpy.data.meshes.remove(stale)
        self.report["triangles"] = sum(p.triangles for p in parts if isinstance(p, Surface))
        self.report["scattered"] = {p.name: len(p.points) for p in parts if isinstance(p, Scatter)}
        self.report["triangles_drawn"] = sum(p.triangles for p in parts)
        self.report["seconds"] = round(time.perf_counter() - start, 2)


def _surface(name: str, part: Surface, params, kind: str, collection):
    total = np.diff(np.r_[part.starts, len(part.corners)])
    obj = mesh_object(name, MeshData(part.points, part.corners, part.starts, total, None, part.attributes), collection)
    obj.data.materials.append(materials.make(part.material, params, kind))
    return obj


def _shapes(part: Scatter, params, kind: str):
    """The collection that holds the small shapes of a scatter, made once for all plants that share them."""
    name = f"plants_{kind}_{part.name}_{hashlib.sha1(part.key.encode()).hexdigest()[:8]}"
    ready = bpy.data.collections.get(name)
    if ready is not None:
        return ready
    group = hidden_collection(name)
    for i, shape in enumerate(part.shapes):
        if isinstance(shape, Model):
            made = _to_mesh(f"{name}_{i:04d}", shape.arrays, {k: materials.make(material, params, kind) for k, material in shape.materials.items()})
            group.objects.link(bpy.data.objects.new(f"{name}_{i:04d}", made))
        else:
            _surface(f"{name}_{i:04d}", shape, params, kind, group)
    return group


def _scatter(name: str, part: Scatter, params, kind: str, collection):
    group = _shapes(part, params, kind)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(part.points))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(part.points, np.float32).ravel())
    scale = np.asarray(part.scale, float)
    scale = np.repeat(scale[:, None], 3, axis=1) if scale.ndim == 1 else scale
    layers = [("gs_rot", "FLOAT_VECTOR", "vector", _euler_xyz(part.frames)), ("gs_scale", "FLOAT_VECTOR", "vector", scale), ("gs_variant", "INT", "value", part.pick)]
    layers += [(key, "FLOAT_VECTOR", "vector", values) if np.ndim(values) == 2 else (key, "FLOAT", "value", values) for key, values in part.attributes.items()]
    for key, sort, field, values in layers:
        mesh.attributes.new(key, sort, "POINT").data.foreach_set(field, np.ascontiguousarray(values, np.int32 if sort == "INT" else np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.modifiers.new("geosky_scatter", "NODES").node_group = _instancer_nodes(name + "_nodes", group)
    return obj


class Standing:
    """All plants of a scene, for the builder: grown and drawn roughly by :func:`stand`, so that cameras can be set to them, and drawn as
    finely as those cameras see them by :meth:`draw`."""

    def __init__(self, plants: list[Plant], entries: list[dict]):
        self.plants, self.entries = plants, entries                       # the entries of the spec that came to stand, one for each plant
        self.objects = [o for p in plants for o in p.objects]
        self.reports = [p.report for p in plants]
        #: x, y, the radius taken up on the ground and that of the shade, for the grass
        self.feet = [(float(p.place.origin[0]), float(p.place.origin[1]), 1.05 * p.body.foot, 0.35 * p.report["width_m"]) for p in plants if p.body.foot > 0.0]

    def draw(self, cameras, resolution) -> None:
        bpy.context.view_layer.update()
        eyes = eyes_of(cameras, resolution)
        for plant in self.plants:
            plant.draw(eyes)
        for camera in cameras:  # a camera a hand's breadth from a seedling must not look through it
            gap = min((float(np.linalg.norm(np.array(camera.location) - p.place.origin)) for p in self.plants), default=1.0)
            camera.data.clip_start = min(camera.data.clip_start, max(0.1 * gap, 1e-4))


def stand(entries: list[dict], collection, ground_at=None, wood=(), stones=(), obstacles=(), trees=(), land=None, wind: dict | None = None, seed: int = 0,
          notes: list | None = None, walls=()) -> Standing:
    """Grow the plants of a spec, as :func:`geosky.spec.normalize` lists them, and stand them on the ground or on what they hold on to.
    ``trees`` are the scene's grown trees as (tree, resolved spec, entry), in the order of ``wood``, and ``walls`` its walls as
    :class:`geosky.plants.support.Wall`. ``land`` is the sampler of the terrain, which knows
    where water stands, and ``wind`` the spec of the grass, whose wind blows through the plants as well. What does not concern one plant goes into ``notes``."""
    plants, stood, supports, waters = [], [], Supports(trees, wood, stones, ground_at, walls), Waters(land)
    solid = [(float(sk.pos[0][0]), float(sk.pos[0][1]), 1.5 * float(sk.radius[0])) for sk in wood if len(sk.pos)]
    bpy.context.view_layer.update()
    solid += [(o.matrix_world.translation.x, o.matrix_world.translation.y, 0.45 * max(o.dimensions.x, o.dimensions.y)) for o in stones]
    crowd = stands.Crowd()
    entries = scatter.settle(entries, waters, ground_at, seed, notes if notes is not None else [], solid)
    for entry in entries:
        found, on, start, said = species.resolve(entry), entry.get("on"), entry.get("position"), []
        climbs = getattr(found["module"], "HOLDS_ON", False)
        if on is not None and not climbs:
            said, on = [f"{entry['name']}: on ignored, since this plant stands on the ground"], None
        if on is not None and on != "ground":
            bpy.context.view_layer.update()                               # where the rocks are
        held = supports.of(on, entry["name"], getattr(found["params"], "thinnest", 0.05))
        if entry.get("left_out"):
            continue
        within = scatter.room(entry, waters)
        spot = [float(v) for v in (start or (0.0, 0.0))] if within is None else [0.5 * (within[0] + within[2]), 0.5 * (within[1] + within[3])]
        z = spot[2] if len(spot) > 2 else (float(np.ravel(ground_at(spot[0], spot[1]))[0]) if ground_at else 0.0)
        place = Place(np.array([spot[0], spot[1], z]) if held is None else held.foot, ground_at, list(wood), list(stones), list(obstacles), bool(entry.get("copies")),
                      waters=waters, within=within, open=scatter.Open(entry), crowd=crowd if within is not None else None)
        if climbs:
            place.on, place.start, place.shade = held, start, supports.shade()
        if isinstance(found["params"], breeze.BreezeParams):
            breeze.take_wind(found["params"], entry.get("params") or {}, wind)
        if entry.get("copies"):
            entry["copies"] = scatter.copies({**entry, "position": spot}, waters, seed)
        plant = Plant(entry, place, collection, [held.drawn(place.origin)] if isinstance(on, dict) else None, found)
        plant.notes += said + scatter.remarks(entry, plant.body, place)
        plant.draw()
        if hasattr(plant.body, "claims"):
            x, y, dense = plant.body.claims()
            crowd.add(x + place.origin[0], y + place.origin[1], dense)
        plants.append(plant)
        stood.append(entry)
    return Standing(plants, stood)
