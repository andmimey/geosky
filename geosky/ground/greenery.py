"""Living cover on a rock: moss that stands on the stone as plants, not as paint.

It is made of three layers, the way it grows. A dark film of roots and old shoots holds on to the
stone. On it stand cushions, rounded heaps that swell from their middle and keep a little apart. And
the cushions are built of tufts: leafy shoots, a few millimeters to a few centimeters tall, with taller
shoots that branch like small trees where a hollow keeps the wet (as the tree moss Climacium does).

Where it holds. Each place on the stone gets a score: hollows and ledges that face up hold water and
dust, ridges, knobs and steep faces do not, and a slow noise stands for the luck of the first spores. The share
of the stone asked for is covered from the best places down, so moss that spreads keeps what it has. Behind
its edge it is older, and so taller. "Up" is away from the ground on a rock that lies there, and away from the
middle on one that has worn into a ball.

Its color follows the water. In hollows and shade it is a deep wet green, on open crowns a light yellow-green, and
around bare stone, where it dries out first, straw and olive.

Everything is tied to directions from the middle of the rock. A plant therefore keeps its place while the
stone under it wears away, and a sequence of ages shows the same moss growing.

``grow`` and ``plants`` are plain numpy. ``build`` makes the Blender objects: one mesh of cushions and one
cloud of points that carries an instance of a small plant model on each point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .terrain_noise import _MASK, _table, fbm3, noise3

# Share of the greatest height that moss reaches on open stone, and how much of a height is cushion, not shoots.
OPEN, BODY = 0.46, 0.66
# Score between the edge of the moss and its full height.
BEHIND = 0.42
GOLDEN = 2.399963229728653


@dataclass
class Cover:
    """What grows at each point of a rock's mesh."""

    growth: np.ndarray      # (n,) 0 bare, 1 fully grown
    height: np.ndarray      # (n,) meters the cushions stand above the stone
    limit: float            # the score at the edge of the moss
    share: float            # covered share of the surface
    tint: np.ndarray        # (n,) 0 to 1, dark to fresh, for the cushions under the shoots


@dataclass
class Plants:
    """Places for the plant models."""

    points: np.ndarray      # (n, 3) meters
    axis: np.ndarray        # (n, 3) direction each grows in
    size: np.ndarray        # (n,) height in meters
    spin: np.ndarray        # (n,) radians about its axis
    kind: np.ndarray        # (n,) index of the model
    tint: np.ndarray        # (n,) 0 to 1, dark to fresh
    dry: np.ndarray         # (n,) 0 to 1, green to straw
    age: np.ndarray         # (n,) 0 at the edge of the moss, 1 in old growth


def _smooth(x, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def cushions(at: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rounded heaps in cells of size 1: height above the ground between them (0 to 1) and a number per heap (0 to 1).

    Each cell of a lattice holds one dome of its own width at its own place. Where domes meet the higher one shows,
    which leaves a crease between them.
    """
    perm, grad = _table(seed, 3)
    base = np.floor(at)
    cell = base.astype(np.int64)
    best, name = np.zeros(len(at), np.float32), np.zeros(len(at), np.float32)
    lots = (np.arange(_MASK + 1) * 0.6180339887) % 1.0
    for dx in (-1, 0, 1):
        px = perm.take((cell[:, 0] + dx) & _MASK)
        for dy in (-1, 0, 1):
            pxy = perm.take((px + cell[:, 1] + dy) & _MASK)
            for dz in (-1, 0, 1):
                index = perm.take((pxy + cell[:, 2] + dz) & _MASK)
                off = at - base - np.array([dx, dy, dz], np.float32) - 0.5 - 0.42 * grad[index]
                width = 0.42 + 0.34 * lots.take(index)
                dome = np.sqrt(np.maximum(1.0 - (off * off).sum(axis=1) / (width * width), 0.0)) * (0.55 + 0.6 * width)
                higher = dome > best
                best[higher], name[higher] = dome[higher], lots.take((index[higher] * 7 + 13) & _MASK)
    return best, name


class _Ground:
    """What the moss finds at places on the stone."""

    def __init__(self, rock, p, seed: int, points: np.ndarray):
        self.p, self.seed = p, (int(seed) + 6100) & 0x7FFFFFFF
        solid, ball = rock.solid, rock.ball
        self.solid = solid
        self.way = _unit(points - rock.middle)
        self.facing = solid.facing(points, 0.05 * ball)
        self.up = _unit((1.0 - p.wear) * np.array([0.0, 0.0, 1.0]) + p.wear * self.way)
        level = np.einsum("ij,ij->i", self.facing, self.up)
        near, wide = (solid.hollow(points, self.facing, share * ball) for share in (0.10, 0.28))
        ridge = np.clip(1.0 + solid.distance(points - 0.12 * ball * self.facing) / (0.12 * ball), 0.0, 1.0)
        self.hollow = 0.45 * near + 0.55 * wide
        way = self.way.astype(np.float32)
        luck = fbm3(way * 2.6 + 11.0, self.seed, 4, 0.55)
        # On a ball the high knobs stand in the wind.
        high = np.clip(np.linalg.norm(points - rock.middle, axis=1) / ball - 1.0, -0.06, 0.10)
        self.score = (0.75 + 1.0 * p.wear) * level + 1.15 * self.hollow - (0.55 + 0.35 * p.wear) * ridge + (0.85 - 0.25 * p.wear) * luck
        self.score -= 5.0 * p.wear * high
        # How open the place is to sun and wind, with drifts of its own: 0 wet shade, 1 a dry crown.
        self.open = np.clip(0.62 + 0.45 * ridge - 1.25 * self.hollow + 2.0 * high + 0.50 * fbm3(way * 5.2 + 3.0, self.seed + 5, 4, 0.6), 0.0, 1.0)
        # Taller growth: in hollows, and in woods of its own.
        self.tall = _smooth(self.hollow + 0.42 * fbm3(way * 3.9 - 5.0, self.seed + 1, 3), 0.10, 0.50)
        # Two sizes of cushions, both in proportion to how high the moss grows. They sit on a ball, not on the stone,
        # so that they do not slide or change shape while the stone wears.
        place = way * np.float32(ball)
        place = place + np.float32(0.35 * p.greenery_height) * noise3(place / np.float32(1.4 * p.greenery_height), self.seed + 2, 3)
        big, self.name = cushions(place / np.float32(1.55 * p.greenery_height), self.seed + 3)
        small, other = cushions(place / np.float32(0.80 * p.greenery_height), self.seed + 4)
        small = 0.52 * small
        self.name = np.where(small > big, other, self.name)
        self.dome = np.maximum(big, small)
        # Moss starts as single cushions, so at its edge some stand alone and others are still missing.
        self.score = self.score + 0.42 * (self.name - 0.5) + 0.22 * (np.minimum(self.dome, 0.6) - 0.3)

    def grown(self, limit: float) -> np.ndarray:
        return np.clip((self.score - limit) / BEHIND, 0.0, 1.0)

    def cushion(self, points: np.ndarray, grown: np.ndarray) -> np.ndarray:
        """Height in meters of the cushions at ``points``, less where the stone across a crack leaves no room."""
        height = BODY * self.reach(grown) * self.dome
        ahead = np.maximum(1.6 * height, 1e-6)
        return height * np.clip(self.solid.distance(points + ahead[:, None] * self.facing) / ahead, 0.0, 1.0)

    def reach(self, grown: np.ndarray) -> np.ndarray:
        """Height in meters that the moss has here, cushion and shoots together, on the crown of a cushion."""
        return self.p.greenery_height * (OPEN + (1.0 - OPEN) * self.tall) * grown ** 0.6


def grow(rock, p, seed: int) -> Cover:
    """How far the moss has grown at each vertex of ``rock``, a RockMesh with its solid."""
    points = rock.points.astype(np.float64)
    ground = _Ground(rock, p, seed, points)
    limit = float(np.quantile(ground.score, 1.0 - p.greenery))
    grown = ground.grown(limit)
    height = ground.cushion(points, grown)
    return Cover(grown.astype(np.float32), height.astype(np.float32), limit, float((grown > 0.0).mean()), tint_of(ground, 0.5).astype(np.float32))


def plants(rock, cover: Cover, p, seed: int) -> Plants:
    """Places, sizes and directions of the plants. A plant keeps its number, turn and model whatever the rock's age."""
    spacing = 0.27 * p.greenery_height / np.sqrt(p.greenery_density)
    count = int(min(4.0 * np.pi * (rock.ball / spacing) ** 2, 1_500_000))
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 6200])
    # Evenly spread directions from a spiral, shaken so that no rows show.
    k = np.arange(count) + 0.5
    level = 1.0 - 2.0 * k / count
    ring = np.sqrt(1.0 - level * level)
    way = np.stack([ring * np.cos(GOLDEN * k), ring * np.sin(GOLDEN * k), level], axis=1)
    way = _unit(way + rng.normal(0.0, 0.42 * spacing / rock.ball, way.shape))
    own = rng.random((count, 5))
    lean = rng.normal(0.0, 0.20, (count, 3))
    far = float(np.linalg.norm(rock.points - rock.middle, axis=1).max()) * 1.02
    spots = rock.solid.cast(rock.middle, way, far)
    found = np.isfinite(spots[:, 0])
    way, own, lean, spots = way[found], own[found], lean[found], spots[found]
    ground = _Ground(rock, p, seed, spots)
    # Plants at the edge of the moss start one by one.
    grown = np.clip(ground.grown(cover.limit) * 1.15 - 0.15 * own[:, 0], 0.0, 1.0)
    points = spots + ground.cushion(spots, grown)[:, None] * ground.facing
    keep = grown > 0.004
    ground.score, ground.tall, ground.dome, ground.name, ground.open = (v[keep] for v in (ground.score, ground.tall, ground.dome, ground.name, ground.open))
    points, own, lean, grown, facing, up = points[keep], own[keep], lean[keep], grown[keep], ground.facing[keep], ground.up[keep]
    reach = ground.reach(grown)
    # Shoots are longest on the crown of a cushion and in the hollows, where the branching kind stands.
    tall = own[:, 1] < 0.34 * ground.tall ** 1.5
    size = np.where(tall, (0.62 + 0.45 * own[:, 2]) * reach, (1.0 - BODY) * (0.55 + 0.6 * own[:, 2]) * reach * (0.55 + 0.45 * ground.dome))
    size = np.maximum(size, 0.16 * p.greenery_height * grown ** 0.5)
    kind = np.where(tall, TUFTS + (own[:, 3] * TREES).astype(int), (own[:, 3] * TUFTS).astype(int))
    axis = _unit(0.6 * facing + 0.6 * up + lean)
    tint = tint_of(ground, own[:, 4])
    dry = np.clip(1.5 * ground.open - 0.75 - 1.1 * grown + 0.5 * ground.name + 0.25 * own[:, 4], 0.0, 1.0)
    return Plants(points.astype(np.float32), axis.astype(np.float32), size.astype(np.float32), (2.0 * np.pi * own[:, 0]).astype(np.float32),
                  kind.astype(np.int32), tint.astype(np.float32), dry.astype(np.float32), grown.astype(np.float32))


def tint_of(ground: _Ground, own) -> np.ndarray:
    """From dark (0) to fresh green (1): how open the place is, then which cushion it is on, then the plant itself."""
    return np.clip(0.78 * ground.open + 0.30 * ground.name + 0.16 * own + 0.22 * ground.dome - 0.24, 0.0, 1.0)


# ------------------------------------------------------------------------------------- plant models

# How many models there are of the plain tuft and of the branching shoot.
TUFTS, TREES = 5, 4


class _Leaves:
    """Collects leaves, each a folded kite of two triangles, and stems of three sides."""

    def __init__(self):
        self.points, self.faces, self.along = [], [], []

    def leaf(self, foot: np.ndarray, way: np.ndarray, side: np.ndarray, length: float, width: float, along: float, droop: np.ndarray) -> None:
        n = len(self.points)
        middle = foot + 0.45 * length * way
        self.points += [foot, middle + 0.5 * width * side, foot + length * way + droop, middle - 0.5 * width * side]
        self.faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
        self.along += [along - 0.25, along, along + 0.2, along]

    def stem(self, path: np.ndarray, radius: float) -> None:
        n = len(self.points)
        for i, spot in enumerate(path):
            for k in range(3):
                a = 2.0944 * k
                self.points.append(spot + radius * (1.0 - 0.5 * i / len(path)) * np.array([np.cos(a), np.sin(a), 0.0]))
                self.along.append(0.05)
        for i in range(len(path) - 1):
            for k in range(3):
                a, b = n + 3 * i + k, n + 3 * i + (k + 1) % 3
                self.faces += [(a, b, b + 3), (a, b + 3, a + 3)]

    def shoot(self, rng, path: np.ndarray, leaves: int, length: float, width: float, start: float, spread: tuple) -> None:
        """Leaves in a spiral up a path. They stand out at ``spread`` (low on the shoot, at its tip), in radians from it."""
        run = np.linspace(0.0, 1.0, len(path))
        turn = rng.uniform(0.0, 6.28)
        for i in range(leaves):
            t = start + (1.0 - start) * (i + 0.5) / leaves
            foot = np.array([np.interp(t, run, path[:, a]) for a in range(3)])
            ahead = _unit(np.array([np.interp(min(t + 0.1, 1.0), run, path[:, a]) - np.interp(max(t - 0.1, 0.0), run, path[:, a]) for a in range(3)]))
            across = _unit(np.cross(ahead, [0.31, 0.95, 0.05]))
            other = np.cross(ahead, across)
            a = turn + GOLDEN * i
            out = np.cos(a) * across + np.sin(a) * other
            open_ = spread[0] + (spread[1] - spread[0]) * t + rng.normal(0.0, 0.10)
            way = np.cos(open_) * ahead + np.sin(open_) * out
            size = length * (1.0 - 0.35 * t) * rng.uniform(0.8, 1.15)
            self.leaf(foot, way, np.cross(way, out) if abs(way @ out) < 0.99 else across, size, width * size / length, t, 0.10 * size * out)

    def arrays(self) -> dict:
        return {"points": np.array(self.points, np.float32), "faces": np.array(self.faces, np.int32), "along": np.clip(np.array(self.along, np.float32), 0.0, 1.0)}


def tuft(seed: int) -> dict:
    """A handful of upright shoots, about 1 high: seen from above each one is a small star."""
    rng = np.random.default_rng([6300, seed])
    made = _Leaves()
    for i in range(7):
        a, r = GOLDEN * i + rng.uniform(0.0, 0.5), 0.36 * np.sqrt((i + 0.2) / 7)
        foot = np.array([r * np.cos(a), r * np.sin(a), -0.35])
        top = foot * [1.9, 1.9, 0.0] + [*rng.normal(0.0, 0.07, 2), rng.uniform(0.62, 1.0)]
        path = np.array([foot, 0.5 * (foot + top) + [*rng.normal(0.0, 0.04, 2), 0.05], top])
        made.shoot(rng, path, 15, 0.40, 0.115, 0.30, (1.05, 0.35))
    return made.arrays()


def tree(seed: int) -> dict:
    """A shoot that branches from low down like a small tree with a rounded crown, about 1 high."""
    rng = np.random.default_rng([6400, seed])
    made = _Leaves()
    top = np.array([*rng.normal(0.0, 0.08, 2), 0.72])
    made.stem(np.array([[0.0, 0.0, -0.25], [*(0.35 * top[:2] + rng.normal(0.0, 0.03, 2)), 0.3], top]), 0.022)
    count = 19
    for i in range(count):
        t = i / (count - 1)
        foot = top * [1.0, 1.0, 0.26 + 0.74 * t]
        a = GOLDEN * i + rng.uniform(-0.3, 0.3)
        out = np.array([np.cos(a), np.sin(a), 0.0])
        # The longest branches are a third of the way up, and all of them turn upward at the end.
        length = rng.uniform(0.30, 0.42) * (0.62 + 1.5 * t if t < 0.3 else 1.07 - 0.62 * (t - 0.3) / 0.7)
        rise = 0.35 + 1.1 * t
        path = np.array([foot, foot + 0.55 * length * out + [0, 0, 0.45 * length * rise], foot + length * out * (1.0 - 0.35 * t) + [0, 0, length * rise]])
        made.shoot(rng, path, 11, 0.17, 0.070, 0.10, (1.0, 0.45))
    return made.arrays()


def models() -> list[dict]:
    """Points, faces and distance along the shoot of every plant model, in the order ``Plants.kind`` counts them."""
    return [tuft(i) for i in range(TUFTS)] + [tree(i) for i in range(TREES)]


# --------------------------------------------------------------------------------------- Blender

ALONG, TINT, DRY, AGE = "geosky_along", "geosky_tint", "geosky_dry", "geosky_grown"

# Linear reflectance: the shaded foot of a shoot, dark and fresh leaves, the tips of young growth, and dry leaves.
FOOT, DARK, FRESH, TIP, STRAW = (0.030, 0.028, 0.012), (0.042, 0.086, 0.020), (0.235, 0.290, 0.044), (0.400, 0.420, 0.090), (0.310, 0.250, 0.095)


def _leaf_material(p, name: str = "greenery"):
    """Thin wet leaves: light goes through them, and a film of water makes them glint."""
    import bpy

    from .terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    along = g.attribute(ALONG)
    tint = g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=TINT).outputs["Fac"]
    color = g.mix(tint, DARK, FRESH)
    color = g.mix(g.mul(g.step(along, 0.62, 1.05), g.step(tint, 0.15, 0.9, 0.25, 0.85)), color, TIP)
    dry = g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=DRY).outputs["Fac"]
    color = g.mix(g.mul(dry, 0.8), color, STRAW)
    color = g.mix(g.step(along, 0.0, 0.42, 1.0, 0.0), color, FOOT)
    leaf = g.principled(Base_Color=color, Roughness=0.62 - 0.24 * p.wet, Specular_IOR_Level=0.4, Coat_Weight=0.55 * p.wet, Coat_Roughness=0.18)
    through = g.node("ShaderNodeBsdfTranslucent")
    g.plug(through.inputs["Color"], g.vector("MULTIPLY", color, (1.25, 1.35, 0.7)))
    g.output(g.mix_shader(0.32, leaf, through.outputs[0]))
    return mat


def _mat_material(p, name: str = "greenery_mat"):
    """The cushions under the shoots: old brown and green, seen only between the leaves."""
    import bpy

    from .terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    where = g.coords("Object")
    fine = g.noise(where, 9.0 / p.greenery_height, 4.0, 0.7)
    color = g.mix(g.step(fine, 0.35, 0.68), (0.022, 0.026, 0.010), g.mix(g.attribute(TINT), (0.048, 0.078, 0.019), (0.190, 0.225, 0.042)))
    relief = g.bump(fine, 0.12 * p.greenery_height, 1.0)
    g.output(g.principled(Base_Color=color, Roughness=0.9 - 0.25 * p.wet, Normal=relief, Specular_IOR_Level=0.3))
    return mat


def _cushion_mesh(rock, cover: Cover, material):
    """The stone's own surface raised by the height of the moss, with the bare faces left out."""
    import bpy

    ring = cover.height[rock.quads]
    quads = rock.quads[ring.max(axis=1) > 0.0]
    used, index = np.unique(quads, return_inverse=True)
    points = rock.points[used].astype(np.float64)
    # Bare corners go a little below the surface, so that a cushion meets the stone in a clean line.
    lift = np.where(cover.height[used] > 0.0, cover.height[used], -0.0015 * rock.ball)
    points = points + lift[:, None] * rock.solid.facing(points, 0.02 * rock.ball)
    mesh = bpy.data.meshes.new("cushions")
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", index.astype(np.int32).ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    mesh.attributes.new(TINT, "FLOAT", "POINT").data.foreach_set("value", cover.tint[used])
    mesh.materials.append(material)
    return bpy.data.objects.new("cushions", mesh)


def _model_objects(material, collection) -> None:
    import bpy

    for i, model in enumerate(models()):
        mesh = bpy.data.meshes.new(f"moss_{i:02d}")
        mesh.from_pydata(model["points"].tolist(), [], model["faces"].tolist())
        mesh.attributes.new(ALONG, "FLOAT", "POINT").data.foreach_set("value", model["along"])
        mesh.materials.append(material)
        collection.objects.link(bpy.data.objects.new(f"moss_{i:02d}", mesh))


def _turns(axis: np.ndarray, spin: np.ndarray) -> np.ndarray:
    """Euler angles (x, y, z) that stand a model on its ``axis`` after turning it by ``spin`` about itself."""
    x, y, z = axis.T
    # First tip about x, then swing about z: the z axis goes to (sin tip * sin swing, -sin tip * cos swing, cos tip).
    # The spin comes before both, so the three are multiplied out and read back as Euler angles.
    tip, swing = np.arccos(np.clip(z, -1.0, 1.0)), np.arctan2(x, -y)
    cs, ss, ct, st, cw, sw = np.cos(spin), np.sin(spin), np.cos(tip), np.sin(tip), np.cos(swing), np.sin(swing)
    r00, r10 = cw * cs - sw * ct * ss, sw * cs + cw * ct * ss
    r20, r21, r22 = st * ss, st * cs, ct
    return np.stack([np.arctan2(r21, r22), np.arcsin(np.clip(-r20, -1.0, 1.0)), np.arctan2(r10, r00)], axis=1).astype(np.float32)


def _instancer(source):
    """Geometry nodes that put model number ``kind`` on every point, turned and sized by the point's own values."""
    import bpy

    group = bpy.data.node_groups.new("geosky_greenery", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    new, link = group.nodes.new, group.links.new

    def value(name: str, kind: str):
        node = new("GeometryNodeInputNamedAttribute")
        node.data_type = kind
        node.inputs["Name"].default_value = name
        return node.outputs[0]

    into, out = new("NodeGroupInput"), new("NodeGroupOutput")
    points = new("GeometryNodeMeshToPoints")
    link(into.outputs[0], points.inputs["Mesh"])
    parts = new("GeometryNodeCollectionInfo")
    parts.inputs["Collection"].default_value = source
    parts.inputs["Separate Children"].default_value = True
    parts.inputs["Reset Children"].default_value = True
    place = new("GeometryNodeInstanceOnPoints")
    link(points.outputs[0], place.inputs["Points"])
    link(parts.outputs[0], place.inputs["Instance"])
    place.inputs["Pick Instance"].default_value = True
    link(value("kind", "INT"), place.inputs["Instance Index"])
    turn = new("FunctionNodeEulerToRotation")
    link(value("turn", "FLOAT_VECTOR"), turn.inputs[0])
    link(turn.outputs[0], place.inputs["Rotation"])
    link(value("size", "FLOAT"), place.inputs["Scale"])
    link(place.outputs[0], out.inputs[0])
    return group


def build(rock, cover: Cover, p, seed: int, parent, collection) -> tuple[list, dict]:
    """The moss of one rock as Blender objects that move with ``parent``, and some facts for the report."""
    import bpy

    made = plants(rock, cover, p, seed)
    source = bpy.data.collections.new("moss_models")
    _model_objects(_leaf_material(p), source)
    mesh = bpy.data.meshes.new("moss")
    mesh.vertices.add(len(made.points))
    mesh.vertices.foreach_set("co", made.points.ravel())
    for name, kind, values in (("size", "FLOAT", made.size), ("kind", "INT", made.kind), (TINT, "FLOAT", made.tint), (DRY, "FLOAT", made.dry), (AGE, "FLOAT", made.age)):
        mesh.attributes.new(name, kind, "POINT").data.foreach_set("value", values)
    mesh.attributes.new("turn", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", _turns(made.axis, made.spin).ravel())
    moss = bpy.data.objects.new("moss", mesh)
    moss.modifiers.new("moss", "NODES").node_group = _instancer(source)
    objects = [_cushion_mesh(rock, cover, _mat_material(p)), moss]
    for obj in objects:
        obj.matrix_world = parent.matrix_world
        collection.objects.link(obj)
    return objects, {"covered": round(cover.share, 3), "plants": len(made.points), "tallest_m": round(float(made.size.max(initial=0.0)), 4)}
