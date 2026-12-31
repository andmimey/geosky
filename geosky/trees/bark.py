"""Procedural bark, made only with shader nodes (no image textures).

Bark is modeled the way it forms. Every branch starts as a green or brown *shoot*. Within a few
years the shoot gets its *skin*: the thin smooth bark of limbs, with lenticels (breathing pores),
wrinkles, old branch scars and, in some species, flaking patches. Beech, birch and plane keep
their skin for life. In most trees the skin splits as the wood under it grows, and a thick dead
*crust* builds up on the old wood: furrows and ridges, plates, scales or fibers. Weathering
(lichen, algae, moss, damp) lies on top of all three.

Which of the three layers shows at a spot depends on the local branch radius and, for trees that
stay smooth above a rough foot, on the height above the root. All patterns are looked up in the
mesh's straightened-branch coordinates, see :mod:`geosky.trees.mesh`, so they have a real-world
size and no seams.

    from geosky.trees import bark
    material = bark.make_material("oak")
    material = bark.make_material({"preset": "oak", "furrow_depth": 0.03, "moss": 0.6})

For a close-up of bark alone, :func:`trunk_piece` makes a piece of trunk without growing a tree:

    trunk = bark.trunk_piece("oak", diameter=1.1, height=3.0)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace

from ..paramset import P as _P, ParamSet
from .bark_presets import PRESETS

__all__ = ["PRESETS", "BarkParams", "make_material", "resolve", "displace_trunk", "trunk_piece"]


def P(default, lo=None, hi=None, doc: str = "", group: str = "crust", choices=None):
    return _P(default, lo, hi, doc, group, choices)


@dataclass
class BarkParams(ParamSet):
    """Settings of one bark. Colors are linear RGB reflectances: 0.03 is wet dark bark, 0.12 to
    0.2 ordinary gray-brown bark, 0.5 the white of a birch."""

    # ------------------------------------------------------------------ shoot
    shoot_color: list = P([0.10, 0.075, 0.04], doc="Color of the youngest shoots.", group="shoot")
    shoot_radius: float = P(0.008, 0.002, 0.05, "Branch radius in meters at which the shoot color has given way to skin. Raise to 0.02 where whole twigs should show the color, as in willow.", "shoot")
    shoot_gloss: float = P(0.4, 0.0, 1.0, "Shine of the shoots. 0 is matte, 1 looks varnished.", "shoot")

    # ------------------------------------------------------------------- skin
    skin_color: list = P([0.17, 0.155, 0.13], doc="Main color of the smooth young bark on limbs (and on the trunk of trees that stay smooth).", group="skin")
    skin_color2: list = P([0.12, 0.11, 0.085], doc="Second skin color, mixed in as soft blotches. Keep it close to skin_color for an even bark.", group="skin")
    skin_gloss: float = P(0.15, 0.0, 1.0, "Shine of the skin. 0.1 for most trees, 0.5 for the polished look of cherry.", "skin")
    wrinkles: float = P(0.3, 0.0, 1.0, "Fine wrinkles that run around the branch. Gives beech and birch their faint level lines.", "skin")
    stripes: float = P(0.0, 0.0, 1.0, "Pale streaks that run along the branch, as on hornbeam and young maple.", "skin")
    stripe_color: list = P([0.32, 0.31, 0.28], doc="Color of the stripes.", group="skin")
    lenticels: float = P(0.3, 0.0, 1.0, "How many breathing pores show. 0 is none, 0.5 scattered, 1 crowded.", "skin")
    lenticel_width: float = P(0.012, 0.001, 0.08, "Length of a lenticel around the branch, in meters.", "skin")
    lenticel_height: float = P(0.0025, 0.0005, 0.03, "Height of a lenticel along the branch, in meters. Much smaller than the width gives level dashes (birch, cherry); equal gives diamonds (poplar).", "skin")
    lenticel_color: list = P([0.07, 0.05, 0.035], doc="Color of the lenticels.", group="skin")
    lenticel_relief: float = P(0.0008, -0.004, 0.004, "How far lenticels stand out, in meters. Negative sinks them.", "skin")
    lenticel_bands: float = P(0.0, 0.0, 1.0, "Gathers the lenticels into level bands around the trunk, as on cherry. 0 spreads them evenly.", "skin")
    peel: float = P(0.0, 0.0, 1.0, "Papery layers that lift and curl in level strips (birch, cherry).", "skin")
    peel_color: list = P([0.42, 0.29, 0.20], doc="Color of the fresh layer uncovered where paper has peeled.", group="skin")
    scars: float = P(0.0, 0.0, 1.0, "Old branch scars with drooping eyebrow lines. Dark ones make the black triangles of birch, pale ones the eyes of beech.", "skin")
    scar_size: float = P(0.10, 0.01, 0.4, "Width of a branch scar in meters on a trunk 50 cm thick; smaller on thinner wood.", "skin")
    scar_color: list = P([0.03, 0.026, 0.022], doc="Color of the branch scars.", group="skin")
    patches: float = P(0.0, 0.0, 1.0, "Flaking skin: share of the surface where the outer layer has fallen and younger layers show. 0 switches flaking off, 0.5 is the camouflage of plane.", "skin")
    patch_size: float = P(0.09, 0.005, 0.5, "Typical width of a flaked patch, in meters.", "skin")
    patch_stretch: float = P(1.6, 0.3, 30.0, "Length of the patches along the branch divided by their width. 1.5 for plane, 8 and more for the ribbons of eucalyptus.", "skin")
    patch_colors: list = P([[0.30, 0.28, 0.17], [0.20, 0.20, 0.13], [0.42, 0.38, 0.24]], doc="Three colors of the layers under the skin, from the one uncovered first to the freshest.", group="skin")
    patch_step: float = P(0.0015, 0.0, 0.01, "Thickness of one flaking layer, in meters. Sets the shadow line at the edge of a patch.", "skin")

    # ------------------------------------------------------------------ crust
    crust: str = P("furrowed", doc="Build of the old bark: none (the skin lasts for life), furrowed (ridges that are islands with furrows all around), netted (thick layered ridges that part and join in one net, as on old oaks), plated (flat plates or scales between cracks), fibrous (long strips).", choices=("none", "furrowed", "netted", "plated", "fibrous"))
    crust_start: float = P(0.04, 0.003, 1.0, "Branch radius in meters at which the skin begins to crack into old bark.")
    crust_full: float = P(0.16, 0.005, 2.0, "Branch radius in meters at which old bark covers everything and has its full depth.")
    crust_foot: float = P(0.0, 0.0, 15.0, "If above 0, old bark forms only on the trunk below about this height in meters (birch 1 to 2, poplar 2 to 4). 0 lets the radius alone decide.")
    crust_color: list = P([0.20, 0.17, 0.135], doc="Weathered color of the ridge tops or plates.")
    crust_color2: list = P([0.13, 0.105, 0.08], doc="Second color of the old bark, mixed in as patches and from plate to plate.")
    inner_color: list = P([0.16, 0.085, 0.05], doc="Color of freshly broken bark, seen on the flanks of furrows and where flakes have dropped. Usually redder.")
    furrow_color: list = P([0.035, 0.026, 0.02], doc="Color at the bottom of cracks and furrows.")
    ridge_width: float = P(0.04, 0.004, 0.3, "Width of a ridge or plate in meters, on a trunk 50 cm thick.")
    ridge_length: float = P(0.22, 0.004, 3.0, "Length of a ridge or plate along the trunk in meters. Five times the width gives interlaced ridges, one to two times gives plates, twenty times gives strips. In netted crust it is the distance over which furrows sway and close: raise it for longer, straighter ridges.")
    furrow_depth: float = P(0.018, 0.0, 0.10, "Depth of the furrows in meters on a trunk 50 cm thick. The main control of how rough the tree looks from afar.")
    furrow_width: float = P(0.45, 0.02, 1.0, "Share of the ridge width taken up by the furrow. 0.1 is a thin crack between flat plates, 0.6 an open valley between rounded ridges. In netted crust it widens the narrow and the large furrows alike.")
    wander: float = P(0.6, 0.0, 2.0, "How much the ridges weave from side to side. 0 is straight, 1 is gnarled.")
    irregular: float = P(0.5, 0.0, 1.0, "How uneven the furrows are: at 0 every furrow has the same depth, at 1 many fade out and neighboring ridges fuse. In netted crust it closes the narrow furrows: at 0 nearly all are open, at 1 about two thirds.")
    open_furrows: float = P(0.5, 0.0, 1.0, "Netted crust: how much of the bark is parted by large furrows that open into upright lenses. 0 leaves only the narrow cracks between ridges, 1 is the deeply split trunk of a very old tree.")
    cross_cracks: float = P(0.35, 0.0, 1.0, "Smaller cracks that cut the ridges into blocks.")
    flakes: float = P(0.3, 0.0, 1.0, "Thin layers lying on the plates like torn paper, seen as steps on their surface. High for pine and larch.")
    flake_height: float = P(0.0012, 0.0, 0.01, "Thickness of one flake layer, in meters.")
    lift: float = P(0.0, 0.0, 1.0, "Lifts the lower edge of every plate so that plates overlap like shingles (spruce, old maple).")
    grain: float = P(0.0016, 0.0, 0.01, "Height of the fine roughness of old bark, in meters.")
    plate_contrast: float = P(0.35, 0.0, 1.0, "How much neighboring plates differ in tone.")

    age: float | None = P(None, 1.0, 140.0, "Years the trunk had stood when its bark looked like this. It shows the bark of an old trunk as it was earlier, and in pictures that follow each other the bark grows old with every ridge in its place: smooth skin at 10, the first cracks at 15 to 25, furrows that open and deepen, lichen, and moss last. Leave empty for the bark as the other numbers describe it, which is that of a trunk of 140 years. The trunk keeps its thickness, and thin wood on the same tree gets a younger bark too.", "form")

    # ------------------------------------------------------------------- form
    girth_scaling: float = P(0.6, 0.0, 1.0, "How ridge and patch widths follow thickness. 0 keeps them the same size everywhere; 1 scales them with the branch, so thin limbs carry thin ridges.", "form")
    twist: float = P(0.0, -3.0, 3.0, "Spiral grain in radians per meter of height. 0.3 is a slight twist (horse chestnut), 1 a strong one (old olive).", "form")
    lumps: float = P(0.0, 0.0, 1.0, "Large swellings and hollows of the wood below the bark, for gnarled old trees.", "form")
    relief: float = P(1.0, 0.0, 3.0, "Multiplies every height in the bark at once.", "form")

    # ------------------------------------------------------------- weathering
    tone_variation: float = P(0.35, 0.0, 1.0, "Slow changes of lightness over the trunk.", "weathering")
    lichen: float = P(0.25, 0.0, 1.0, "Pale crusts of lichen. 0.2 is a clean city tree, 0.7 a field tree in moist air.", "weathering")
    lichen_color: list = P([0.33, 0.36, 0.28], doc="Color of the lichen.", group="weathering")
    lichen_coat: float = P(0.0, 0.0, 1.0, "Thin dusty lichen spread over the ridge tops in lichen_color, leaving the furrows bare. 0.3 pale patches here and there, 0.7 the chalky gray-green of an old oak in clean air. Raises the contrast between ridges and furrows.", "weathering")
    algae: float = P(0.25, 0.0, 1.0, "Green film on the north side and in shade.", "weathering")
    moss: float = P(0.0, 0.0, 1.0, "Cushions of moss at the foot, in furrows and on the upper side of limbs.", "weathering")
    damp: float = P(0.0, 0.0, 1.0, "Moisture left by rain in upright tracks, in netted crust only in the furrows: darker bark with a soft shine. 0 is dry, 0.5 the day after rain, 1 soaked.", "weathering")
    damp_foot: float = P(0.35, 0.0, 1.0, "Darkens the lowest half meter of the trunk, where rain splashes and soil keeps it moist.", "weathering")

    # ----------------------------------------------------------------- output
    displacement: str = P("bump", doc="bump shades the relief and works on any mesh. true also moves the surface, for close-ups. It needs a finely divided mesh: build with bump and call displace_trunk().", group="output", choices=("bump", "true"))


def resolve(spec: dict | str | None) -> BarkParams:
    """The full parameter set for a preset name or a ``{"preset": name, ...overrides}`` spec."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    name = spec.pop("preset", "generic")
    if name not in PRESETS:
        raise ValueError(f"Unknown bark preset {name!r}. Known: {sorted(PRESETS)}")
    spec.pop("description", None)
    base = {k: v for k, v in PRESETS[name].items() if k != "description"}
    return BarkParams.from_dict({**base, **spec})


#: years of the trunk that the numbers of a preset describe
GROWN = 140.0
#: years for which a trunk in the open adds rings of about one width; from then on it adds about the same area of wood each
#: year, in ever narrower rings (J. White, Estimating the age of large and veteran trees in Britain, Forestry Commission 1998)
WIDE_RINGS = 80.0


def girth_at(age: float) -> float:
    """The thickness of a trunk at ``age`` as a share of its thickness at GROWN years."""
    grown = lambda years: years / WIDE_RINGS if years <= WIDE_RINGS else math.sqrt(2.0 * years / WIDE_RINGS - 1.0)
    return grown(age) / grown(GROWN)


def aged(p: BarkParams) -> BarkParams:
    """``p`` with its ``age`` worked into the other numbers.

    Bark cracks because the wood under it grows, so a spot looked at an earlier age as thinner wood looks now: the radii at which
    crust starts and is full go up as the trunk was thinner. Lichen and moss need time and not girth, and arrive one after another.
    """
    if p.age is None:
        return p
    girth = girth_at(p.age)

    def arrived(first: float) -> float:
        t = min(max((p.age - first) / (GROWN - first), 0.0), 1.0)
        return max(t * t * (3.0 - 2.0 * t), 1e-6)     # never 0, which would leave a layer out and move the patterns of those after it

    return replace(p, crust_start=p.crust_start / girth, crust_full=p.crust_full / girth, open_furrows=p.open_furrows * girth,
                   cross_cracks=p.cross_cracks * girth, flakes=p.flakes * girth, irregular=1.0 - (1.0 - p.irregular) * girth,
                   plate_contrast=p.plate_contrast * girth, algae=p.algae * arrived(5.0), lichen=p.lichen * arrived(10.0),
                   lichen_coat=p.lichen_coat * arrived(25.0), moss=p.moss * arrived(40.0))


def make_material(spec: dict | str | None = None, seed: int = 0):
    """The bark material for ``spec``, built on first use and reused after that.

    ``spec`` is a preset name or ``{"preset": name, ...overrides}``, see :class:`BarkParams`.
    ``seed`` moves the pattern; the mesh already gives every branch its own part of it.
    """
    import bpy

    from . import bark_layers

    params = resolve(spec)
    name = spec if isinstance(spec, str) else (spec or {}).get("preset", "generic")
    key = hashlib.sha1(json.dumps([params.to_dict(), int(seed)], sort_keys=True).encode()).hexdigest()[:12]
    for mat in bpy.data.materials:
        if mat.get("geosky_bark") == key:
            return mat
    mat = bpy.data.materials.new(f"geosky_bark_{name}")
    mat["geosky_bark"] = key
    mat["geosky_bark_spec"] = json.dumps({"preset": name, **params.to_dict()})
    mat["geosky_bark_seed"] = int(seed)
    bark_layers.build_nodes(mat, aged(params), seed=int(seed))
    return mat


def displace_trunk(wood, height: float = 3.0, edge_pixels: float = 1.5, edge_length: float | None = None):
    """Give the lower trunk of a tree real relief, for close-ups. Returns the new trunk object.

    The faces of the trunk below ``height`` meters move from ``wood`` into an object of their own,
    with the same bark set to ``displacement="true"`` and a modifier that divides it at render
    time until its edges are about ``edge_pixels`` long in the picture. The rest of the tree keeps
    its light mesh and bump. Memory and time grow with the area of trunk in view.

    For a moving camera give ``edge_length`` in meters instead: the trunk is then divided the same
    way in every frame, so its finest detail does not shimmer. It is divided out of view too, so
    keep ``height`` low: 0.001 on a trunk 1 m thick makes about 3 million faces per meter of height.
    """
    import bpy
    import numpy as np

    from .bark_layers import BURIED
    from .build import mesh_object
    from .mesh import MeshData

    mesh = wood.data
    material = mesh.materials[0]
    if "geosky_bark_spec" not in material:
        raise ValueError(f"{wood.name} does not carry a bark material made by make_material()")

    def read(items, field, width, dtype):
        out = np.empty(len(items) * width, dtype)
        items.foreach_get(field, out)
        return out.reshape(-1, width) if width > 1 else out

    corners = read(mesh.loops, "vertex_index", 1, np.int32)
    start = read(mesh.polygons, "loop_start", 1, np.int32)
    total = read(mesh.polygons, "loop_total", 1, np.int32)
    verts = read(mesh.vertices, "co", 3, np.float32)
    uv = read(mesh.uv_layers["UVMap"].data, "uv", 2, np.float32)
    attributes = {}
    for name in ("gs_rest", "gs_radius", "gs_age", "gs_branch", "gs_order", "gs_light"):
        width = 3 if name == "gs_rest" else 1
        attributes[name] = read(mesh.attributes[name].data, "vector" if width == 3 else "value", width, np.float32)

    on_trunk = attributes["gs_order"] < 0.5
    ground = verts[on_trunk, 2].min() + BURIED
    low = on_trunk & (verts[:, 2] < ground + height)
    chosen = np.logical_and.reduceat(low[corners], start)
    if not chosen.any():
        raise ValueError(f"{wood.name} has no trunk below {height} m")

    def part(faces) -> MeshData:
        keep = np.repeat(faces, total)
        used, loops = np.unique(corners[keep], return_inverse=True)
        count = total[faces]
        return MeshData(verts=verts[used], loops=loops, loop_start=np.cumsum(count) - count, loop_total=count,
                        uv=uv[keep], attributes={k: v[used] for k, v in attributes.items()})

    collection = wood.users_collection[0]
    trunk = mesh_object(wood.name + "_trunk", part(chosen), collection=collection)
    rest = mesh_object(wood.name + "_rest", part(~chosen), collection=collection)
    trunk.parent, trunk.matrix_world = wood.parent, wood.matrix_world.copy()
    spec = json.loads(material["geosky_bark_spec"])
    trunk.data.materials.append(make_material({**spec, "displacement": "true"}, seed=material["geosky_bark_seed"]))
    rest.data.materials.append(material)
    wood.data = rest.data
    bpy.data.objects.remove(rest)
    bpy.data.meshes.remove(mesh)
    _dice(trunk, edge_pixels, edge_length)
    return trunk


def _dice(trunk, edge_pixels: float, edge_length: float | None) -> None:
    """Divide ``trunk`` at render time until its edges are about ``edge_pixels`` long in the picture,
    or ``edge_length`` meters long on the trunk."""
    dice = trunk.modifiers.new("geosky_bark_dice", "SUBSURF")
    dice.levels = 0
    dice.use_adaptive_subdivision = True
    dice.adaptive_space = "PIXEL" if edge_length is None else "OBJECT"
    dice.adaptive_pixel_size = edge_pixels
    if edge_length is not None:
        dice.adaptive_object_edge_length = edge_length


def trunk_piece(spec: dict | str | None = None, diameter: float = 1.0, height: float = 3.0, seed: int = 0,
                uneven: float = 1.0, relief: bool = True, edge_pixels: float = 1.5, edge_length: float | None = None,
                low: float | None = None, facing: float = 180.0, arc: float = 360.0, name: str = "trunk", collection=None):
    """A piece of trunk with bark on it, standing at the origin, for close-ups and for comparing barks.

    ``spec`` and ``seed`` go to :func:`make_material`. The piece is ``diameter`` meters thick at
    breast height and runs from just below the ground to ``height`` meters, open at the top.
    ``uneven`` sets how far it departs from a cylinder: broad flutes, a slight sway and a swelling
    toward the ground; 0 is a cylinder. With ``relief`` the bark has true depth, divided by
    ``edge_pixels`` or ``edge_length`` as in :func:`displace_trunk`; without it, bump.

    For a close-up from one side, build only what the camera and the shadows need: ``low`` leaves
    out the trunk below that height, and ``arc`` keeps that many degrees of its girth around the
    compass bearing ``facing``. The bark that stays is the same as on the whole piece.
    """
    import numpy as np

    from .bark_layers import BURIED
    from .build import mesh_object
    from .mesh import MeshData

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    rng = np.random.default_rng([seed, 611953])
    sides, rows = 96, max(int((height + BURIED) / 0.04), 2)
    along = np.linspace(0.0, height + BURIED, rows + 1)[:, None]
    z = along - BURIED
    theta = (np.arange(sides) * 2 * np.pi / sides)[None, :]
    mean = 0.5 * diameter * (1.0 + 0.03 * uneven * (1.3 - z)) * (1.0 + 0.35 * uneven * np.exp(-np.maximum(z, 0) / 0.35))
    around = np.zeros((rows + 1, sides))
    for waves in (2, 3, 5, 7):
        phase = rng.uniform(0, 2 * np.pi) + rng.normal(0, 0.35) * z + 0.4 * np.sin(z * rng.uniform(1.0, 2.0))
        around = around + rng.uniform(0.6, 1.2) * np.cos(waves * theta + phase) / waves ** 1.2
    radius = mean * (1.0 + 0.035 * uneven * around)
    x, y = radius * np.cos(theta), radius * np.sin(theta)
    sway = 0.012 * uneven * np.stack([np.sin(1.3 * z[:, 0] + rng.uniform(0, 6)), np.sin(1.1 * z[:, 0] + rng.uniform(0, 6))], 1)
    verts = np.stack([x + sway[:, :1], y + sway[:, 1:], np.broadcast_to(z, x.shape)], -1).reshape(-1, 3)

    i, k = np.meshgrid(np.arange(rows), np.arange(sides), indexing="ij")
    i, k = i.ravel(), k.ravel()
    corner = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
    loops = np.stack([r * sides + c % sides for r, c in corner], 1)
    turns = max(1, round(np.pi * diameter))
    uv = np.stack([np.stack([c / sides * turns, along[r, 0]], -1) for r, c in corner], 1)
    count = len(verts)
    # The sheets of the pattern meet where rest points to +y or -y. Turn those lines away from ``facing``.
    around_ = theta - np.radians(90.0 - facing)
    rest = np.stack([radius * np.cos(around_), radius * np.sin(around_), np.broadcast_to(along + 97.0 * rng.random(), x.shape)], -1).reshape(-1, 3)
    attributes = {"gs_rest": rest, "gs_radius": np.repeat(mean[:, 0], sides), "gs_age": np.full(count, 150.0),
                  "gs_branch": np.full(count, 0.5), "gs_order": np.zeros(count), "gs_light": np.full(count, 0.7)}
    # theta runs counterclockwise from east, a bearing clockwise from north
    aside = (np.degrees((k + 0.5) * 2 * np.pi / sides) - (90.0 - facing) + 180.0) % 360.0 - 180.0
    keep = (abs(aside) <= 0.5 * arc) & (z[i + 1, 0] > (-np.inf if low is None else low))
    used, loops = np.unique(loops[keep], return_inverse=True)
    faces = int(keep.sum())
    data = MeshData(verts=verts[used], loops=loops.ravel(), loop_start=np.arange(faces) * 4, loop_total=np.full(faces, 4),
                    uv=uv[keep].reshape(-1, 2), attributes={name: values[used] for name, values in attributes.items()})
    trunk = mesh_object(name, data, collection=collection)
    if relief:
        spec["displacement"] = "true"
    trunk.data.materials.append(make_material(spec, seed=seed))
    if relief:
        _dice(trunk, edge_pixels, edge_length)
    return trunk
