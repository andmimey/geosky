"""Single conifers on the near slopes of a valley, for the ``near_trees`` of a terrain.

Painted groves hold up from a mile away. Closer to the camera they look flat, so there every tree is a real one: a bole and
whorls of hanging boughs, each a few triangles, that break the skyline and throw shadows. Six models are shared by all trees.
They stand where the ground material paints its groves, and the two hand over to each other with distance.
"""

from __future__ import annotations

import numpy as np

from .terrain_noise import noise2
from .terrain_shape import from_stage, smoothstep

CROWN = 6.0                 # width of a crown in meters
TALL = 18.0                 # height of a tree of scale 1
SPACING = 6.6               # meters between the places where a tree may stand
NEAREST = 190.0             # meters in front of the camera where the first ones stand


def _focal(p) -> float:
    """How many pixels one meter takes up at a distance of one meter."""
    return p.near_trees.get("pixels", 2400) * p.near_trees["lens"] / 36.0


def reach(p) -> tuple[float, float]:
    """The distances in meters between which single trees thin out. At the far one a crown is four pixels wide."""
    far = CROWN * _focal(p) / 4.0
    return 0.8 * far / 1.5, far


def sites(terrain, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the trees stand: points on the ground (n, 3), their sizes, and their heights above the river.

    Only trees that the camera can see are kept, neither outside its picture nor behind a nearer ridge.
    """
    p, surface, fan = terrain.params, terrain.surface, terrain.surface["fan"]
    camera, focal = p.near_trees, _focal(p)
    near, far = reach(p)
    half = 0.5 * camera.get("pixels", 2400) / focal
    rng = np.random.default_rng([seed, 1251])
    bearing, pitch = np.radians([p.view_direction, camera["pitch"]])
    wide = np.round(far * (half + 0.03), -2)
    across, along = np.meshgrid(np.arange(-wide, wide, SPACING), np.arange(NEAREST, far + 10.0, SPACING))
    across = across.ravel() + rng.uniform(-2.9, 2.9, across.size)
    along = along.ravel() + rng.uniform(-2.9, 2.9, along.size)
    inside = np.abs(across) < along * (half + 0.03) + 16.0
    across, along = across[inside], along[inside]

    # the corner of the mesh before each place, and how far it lies into that cell
    r = np.hypot(across, along)
    angle = bearing + np.arctan2(across, along)
    row = np.searchsorted(fan.radius, r).clip(1, len(fan.radius) - 1) - 1
    col = np.searchsorted(fan.angle, angle).clip(1, len(fan.angle) - 1) - 1
    u = (angle - fan.angle[col]) / (fan.angle[col + 1] - fan.angle[col])
    v = (r - fan.radius[row]) / (fan.radius[row + 1] - fan.radius[row])
    rays = len(fan.angle)
    index = row * rays + col

    def sample(a):
        lo = a[index] * (1 - u) + a[index + 1] * u
        hi = a[index + rays] * (1 - u) + a[index + rays + 1] * u
        return lo * (1 - v) + hi * v

    x, y, z = (sample(a) for a in surface["points"].T)
    up = z - camera["height"]
    depth = along * np.cos(pitch) + up * np.sin(pitch)
    rise = up * np.cos(pitch) - along * np.sin(pitch)
    scale = rng.uniform(0.60, 1.32, len(x))
    height = TALL * scale
    visible = (focal * CROWN * scale / np.maximum(depth, 1.0) > 3.6) & (np.abs(rise + 0.5 * height) < half * depth + height + 12.0)
    ground = surface["points"][:-1, 2].reshape(fan.x.shape)
    skyline = np.maximum.accumulate((ground - camera["height"]) / fan.radius[:, None], axis=0)
    visible &= up + height + 8.0 > r * np.minimum(skyline[row, col], skyline[row, col + 1])

    # the same rules as in the ground material: groves on dry ground below the tree line, none on gravel, loose blocks or bare rock
    layers = surface["layers"]
    above, slope, gravel, damp = (sample(layers[k]) for k in ("above", "slope", "gravel", "damp"))
    grove = noise2(x / 172.0, y / 172.0, seed + 1252) + 0.55 * noise2(x / 39.0, y / 39.0, seed + 1253)
    line = p.tree_line + 144.0 * noise2(x / 325.0, y / 325.0, seed + 1254)
    chance = smoothstep(-0.32, 0.31, grove + 0.30 * smoothstep(12.0, 38.0, above) - 0.46 * damp)
    chance *= smoothstep(0.54, 0.33, slope) * smoothstep(line + 40.0, line - 85.0, z)
    chance *= smoothstep(0.7, 3.2, above) * smoothstep(0.15, 0.0, gravel)
    if "talus" in layers:
        chance *= smoothstep(0.66, 0.16, sample(layers["talus"]))
    if "scar" in layers:
        chance *= smoothstep(0.25, 0.0, sample(layers["scar"]))
    if "split" in layers:
        chance *= 1.0 - sample(layers["split"]) * smoothstep(0.29, 0.48, slope)
    chance *= smoothstep(far, near, np.hypot(r, up))
    keep = visible & (rng.random(len(x)) < chance)
    return np.column_stack((x, y, z))[keep], scale[keep], above[keep]


def conifer(seed: int):
    """One tree as mesh data: a tapered bole, and uneven whorls of boughs. Each bough has a ridge, a skirt and a pointed tip."""
    from ..trees.mesh import MeshData

    rng = np.random.default_rng(seed)
    verts, faces, colors = [], [], []
    height = rng.uniform(15.5, 20.0)
    a = np.arange(6) * (np.pi / 3)
    for z, radius in ((-2.2, 0.26), (height, 0.022)):
        verts.extend(np.column_stack((radius * np.cos(a), radius * np.sin(a), np.full(6, z))))
        colors.extend([(0.087, 0.054, 0.032)] * 6)
    for i in range(6):
        j = (i + 1) % 6
        faces.extend([(i, j, j + 6), (i, j + 6, i + 6)])
    green = np.array([0.038, 0.076, 0.035]) * rng.uniform(0.76, 1.23, 3)
    for level in np.linspace(rng.uniform(0.13, 0.32), 0.97, 13):
        length = 3.5 * (1.0 - level) ** 0.65
        count = rng.integers(5, 9)
        for angle in np.arange(count) * (2 * np.pi / count) + rng.uniform(0, 6.28):
            if rng.random() < 0.12:
                continue
            root = np.array([0, 0, level * height + rng.uniform(-0.46, 0.46)])
            length_here = length * rng.uniform(0.74, 1.27)
            out = np.array([np.cos(angle), np.sin(angle), 0.0]) * length_here
            side = np.array([-out[1], out[0], 0.0]) * rng.uniform(0.23, 0.41)
            drop = np.array([0.0, 0.0, -length_here * rng.uniform(0.20, 0.59)])
            elbow = root + 0.60 * out + 0.80 * drop
            start = len(verts)
            verts.extend([root, elbow + side, root + out + drop, elbow - side, root + 0.39 * out + [0, 0, 0.44], elbow - [0, 0, 0.46]])
            tint = green * rng.uniform(0.74, 1.17) * (0.67 + 0.56 * level)
            colors.extend(tint * np.array([0.53, 1.04, 1.19, 0.90, 1.08, 0.52])[:, None])
            for i in range(4):
                j = (i + 1) % 4
                faces.extend([(start + j, start + i, start + 4), (start + i, start + j, start + 5)])
    n = len(faces)
    return MeshData(np.array(verts, np.float32), np.array(faces, np.int32).ravel(), 3 * np.arange(n, dtype=np.int32),
                    np.full(n, 3, np.int32), None, {"gs_needles": np.array(colors, np.float32)})


def plant(terrain, seed: int, haze: dict | None, collection) -> list:
    """Put the trees into the current scene, in the same air as the land around them. Returns the objects."""
    import bpy

    from ..trees import build
    from ..trees.mesh import TwigPoints
    from . import terrain_material as materials
    from .terrain_nodes import Graph

    position, scale, above = sites(terrain, seed)
    n = len(scale)
    if not n:
        return []
    rng = np.random.default_rng([seed, 1255])
    g = Graph(bpy.data.materials.new("near_trees"))
    color = g.node("ShaderNodeAttribute", attribute_name="gs_needles").outputs["Vector"]
    surface = g.principled(Base_Color=color, Roughness=0.89, Specular_IOR_Level=0.17)
    if haze:
        river = g.node("ShaderNodeAttribute", attribute_name="gs_river_level", attribute_type="INSTANCER").outputs["Fac"]
        surface = materials.add_haze(g, surface, haze, g.sub(g.split(g.geometry())[2], river))
    g.output(surface)
    models, objects = build.hidden_collection("near_trees"), []
    for i in range(6):
        tree = build.mesh_object(f"near_tree_{i}", conifer(seed + 1260 + i), collection=models, smooth=False)
        tree.data.materials.append(g.material)
        objects.append(tree)
    turn, lean = rng.uniform(0, 2 * np.pi, n), rng.normal(0.0, 0.048, n)
    axis = np.column_stack((np.cos(turn) * np.sin(lean), np.sin(turn) * np.sin(lean), np.cos(lean)))
    side = np.column_stack((-np.sin(turn), np.cos(turn), np.zeros(n)))
    zeros = np.zeros(n, int)
    points = TwigPoints(position, axis, side, scale, zeros, np.ones(n), rng.random(n), zeros, zeros)
    wood = build.twig_instancer("near_trees", points, zeros == 0, models, collection=collection, seed=seed + 1266)
    wood.data.attributes.new("gs_river_level", "FLOAT", "POINT").data.foreach_set("value", (position[:, 2] - above).astype(np.float32))
    wood.data.update()
    return [*objects, wood]
