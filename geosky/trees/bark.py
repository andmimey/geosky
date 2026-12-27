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
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ..paramset import P as _P, ParamSet
from .bark_presets import PRESETS

__all__ = ["PRESETS", "BarkParams", "make_material", "resolve", "enable_displacement"]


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
    crust: str = P("furrowed", doc="Build of the old bark: none (the skin lasts for life), furrowed (ridges and furrows), plated (flat plates or scales between cracks), fibrous (long strips).", choices=("none", "furrowed", "plated", "fibrous"))
    crust_start: float = P(0.04, 0.003, 1.0, "Branch radius in meters at which the skin begins to crack into old bark.")
    crust_full: float = P(0.16, 0.005, 2.0, "Branch radius in meters at which old bark covers everything and has its full depth.")
    crust_foot: float = P(0.0, 0.0, 15.0, "If above 0, old bark forms only on the trunk below about this height in meters (birch 1 to 2, poplar 2 to 4). 0 lets the radius alone decide.")
    crust_color: list = P([0.20, 0.17, 0.135], doc="Weathered color of the ridge tops or plates.")
    crust_color2: list = P([0.13, 0.105, 0.08], doc="Second color of the old bark, mixed in as patches and from plate to plate.")
    inner_color: list = P([0.16, 0.085, 0.05], doc="Color of freshly broken bark, seen on the flanks of furrows and where flakes have dropped. Usually redder.")
    furrow_color: list = P([0.035, 0.026, 0.02], doc="Color at the bottom of cracks and furrows.")
    ridge_width: float = P(0.04, 0.004, 0.3, "Width of a ridge or plate in meters, on a trunk 50 cm thick.")
    ridge_length: float = P(0.22, 0.004, 3.0, "Length of a ridge or plate along the trunk in meters. Five times the width gives interlaced ridges, one to two times gives plates, twenty times gives strips.")
    furrow_depth: float = P(0.018, 0.0, 0.10, "Depth of the furrows in meters on a trunk 50 cm thick. The main control of how rough the tree looks from afar.")
    furrow_width: float = P(0.45, 0.02, 1.0, "Share of the ridge width taken up by the furrow. 0.1 is a thin crack between flat plates, 0.6 an open valley between rounded ridges.")
    wander: float = P(0.6, 0.0, 2.0, "How much the ridges weave from side to side. 0 is straight, 1 is gnarled.")
    irregular: float = P(0.5, 0.0, 1.0, "How uneven the furrows are: at 0 every furrow has the same depth, at 1 many fade out and neighboring ridges fuse.")
    cross_cracks: float = P(0.35, 0.0, 1.0, "Smaller cracks that cut the ridges into blocks.")
    flakes: float = P(0.3, 0.0, 1.0, "Thin layers lying on the plates like torn paper, seen as steps on their surface. High for pine and larch.")
    flake_height: float = P(0.0012, 0.0, 0.01, "Thickness of one flake layer, in meters.")
    lift: float = P(0.0, 0.0, 1.0, "Lifts the lower edge of every plate so that plates overlap like shingles (spruce, old maple).")
    grain: float = P(0.0016, 0.0, 0.01, "Height of the fine roughness of old bark, in meters.")
    plate_contrast: float = P(0.35, 0.0, 1.0, "How much neighboring plates differ in tone.")

    # ------------------------------------------------------------------- form
    girth_scaling: float = P(0.6, 0.0, 1.0, "How ridge and patch widths follow thickness. 0 keeps them the same size everywhere; 1 scales them with the branch, so thin limbs carry thin ridges.", "form")
    twist: float = P(0.0, -3.0, 3.0, "Spiral grain in radians per meter of height. 0.3 is a slight twist (horse chestnut), 1 a strong one (old olive).", "form")
    lumps: float = P(0.0, 0.0, 1.0, "Large swellings and hollows of the wood below the bark, for gnarled old trees.", "form")
    relief: float = P(1.0, 0.0, 3.0, "Multiplies every height in the bark at once.", "form")

    # ------------------------------------------------------------- weathering
    tone_variation: float = P(0.35, 0.0, 1.0, "Slow changes of lightness over the trunk.", "weathering")
    lichen: float = P(0.25, 0.0, 1.0, "Pale crusts of lichen. 0.2 is a clean city tree, 0.7 a field tree in moist air.", "weathering")
    lichen_color: list = P([0.33, 0.36, 0.28], doc="Color of the lichen.", group="weathering")
    algae: float = P(0.25, 0.0, 1.0, "Green film on the north side and in shade.", "weathering")
    moss: float = P(0.0, 0.0, 1.0, "Cushions of moss at the foot, in furrows and on the upper side of limbs.", "weathering")
    damp_foot: float = P(0.35, 0.0, 1.0, "Darkens the lowest half meter of the trunk, where rain splashes and soil keeps it moist.", "weathering")

    # ----------------------------------------------------------------- output
    displacement: str = P("bump", doc="bump shades the relief and works on any mesh. true also moves the surface, for close-ups; it needs a finely divided mesh, see enable_displacement().", group="output", choices=("bump", "true"))


def resolve(spec: dict | str | None) -> BarkParams:
    """The full parameter set for a preset name or a ``{"preset": name, ...overrides}`` spec."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    name = spec.pop("preset", "generic")
    if name not in PRESETS:
        raise ValueError(f"Unknown bark preset {name!r}. Known: {sorted(PRESETS)}")
    spec.pop("description", None)
    base = {k: v for k, v in PRESETS[name].items() if k != "description"}
    return BarkParams.from_dict({**base, **spec})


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
    bark_layers.build_nodes(mat, params, seed=int(seed))
    return mat


def enable_displacement(obj, edge_pixels: float = 1.0):
    """Prepare a wood mesh for bark with ``displacement="true"``.

    Adds an adaptive subdivision modifier that splits the mesh at render time until its edges are
    ``edge_pixels`` long in the picture. Use it for the few trees whose trunk fills the frame: the
    memory needed grows with the area of bark in view.
    """
    mod = obj.modifiers.get("geosky_bark_dice") or obj.modifiers.new("geosky_bark_dice", "SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = 0
    mod.render_levels = 1
    mod.use_adaptive_subdivision = True
    mod.adaptive_space = "PIXEL"
    mod.adaptive_pixel_size = edge_pixels
    return mod
