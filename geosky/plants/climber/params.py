"""What can be set about a climber. ``ClimberParams().describe()`` returns the whole table.

Leaves and bark are drawn by the trees' own code, so their parameters have the trees' names and ranges: a value that suits a
maple in ``geosky params foliage`` can be copied here.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from ...paramset import P as _P, ParamSet
from ...trees.bark import BarkParams
from ...trees.foliage import FoliageParams

_OF_LEAVES = {f.name: f.metadata for f in fields(FoliageParams)}
_OF_BARK = {f.name: f.metadata for f in fields(BarkParams)}
#: the parameters below that are handed on to the leaf code and to the bark
LEAF, BARK = ["leaf_type", "autumn_colors"], []


def P(default, lo=None, hi=None, doc: str = "", group: str = "growth", choices=None):
    return _P(default, lo, hi, doc, group, choices)


def _leaf(name: str, default, doc: str | None = None, group: str = "blade"):
    """A parameter of the trees' foliage, with its range and, unless another is given, its meaning."""
    of = _OF_LEAVES[name]
    LEAF.append(name)
    return _P(default, of["lo"], of["hi"], doc or of["doc"], group, of["choices"])


def _bark(name: str, default, doc: str | None = None):
    """The same for a parameter of the trees' bark. Colors are hex colors here, as everywhere in the plants."""
    of = _OF_BARK[name]
    BARK.append(name)
    return _P(default, of["lo"], of["hi"], doc or of["doc"], "bark", of["choices"])


@dataclass
class ClimberParams(ParamSet):
    # ------------------------------------------------------------------ holding on
    hold: str = P("cling", doc="How it climbs. cling: rootlets or pads that hold on to any surface, so it goes straight up walls and thick trunks (ivy, Virginia creeper). twine: the shoot winds round a stem and cannot climb a wall or a trunk thicker than grasp allows (wisteria, honeysuckle).", group="hold", choices=("cling", "twine"))
    grasp: float = P(0.17, 0.005, 0.6, "Radius in meters of the thickest stem a twiner can wind round. On anything thicker, or on a wall, it only leans and falls over.", "hold")
    pitch: float = P(48.0, 15.0, 80.0, "How steeply a twiner winds, in degrees from level. 30 lies in close coils, 65 is a long stretched screw.", "hold")
    hand: float = P(1.0, -1.0, 1.0, "Which way a twiner winds, seen from above as it rises: 1 counterclockwise (Chinese wisteria, bindweed), -1 clockwise (Japanese wisteria, honeysuckle, hop).", "hold")

    # ---------------------------------------------------------------------- growth
    shoot_length: float = P(0.62, 0.05, 8.0, "Length in meters that a strong shoot adds in one year once the plant is established.")
    settle: float = P(3.0, 0.5, 10.0, "Years until a young plant grows at full speed. Climbers spend their first years on roots.")
    max_height: float = P(24.0, 0.3, 60.0, "Height in meters above its foot where upward growth stops.")
    spacing: float = P(0.05, 0.015, 0.6, "Distance in meters between neighboring shoots once a place is covered. The first thing to lower when the support shows through, and the main cost: half the spacing is twice the stem and twice the leaves.")
    branching: float = P(0.5, 0.0, 1.0, "Share of the free places beside older stems where a side shoot starts each year. Low leaves single ropes on a bare support, high closes the cover quickly.")
    side_angle: float = P(45.0, 10.0, 90.0, "Angle in degrees at which a side shoot leaves its stem.")
    side_vigor: float = P(0.7, 0.1, 1.2, "Length of a side shoot compared with the shoot it comes from.")
    climb: float = P(1.0, -0.5, 3.0, "How strongly shoots head upward. 0 spreads evenly in every direction, 2 makes straight parallel ropes.")
    wander: float = P(0.55, 0.0, 2.0, "How much shoots weave from side to side.")
    shade_tolerance: float = P(0.9, 0.0, 1.0, "How well it grows in the shade. 1 as well as in the open; at 0.2 it hardly moves on a trunk under a dense crown. In the sun it makes no difference.")
    leaders: int = P(3, 1, 12, "Shoots that a plant sends up from its foot.")
    rooted: int = P(1, 1, 24, "Plants that come up together: spread around the foot of a trunk or rock, along a wall, or a step apart on the ground. They share the room between them. With a position they stand around it.")
    thinnest: float = P(0.07, 0.004, 0.3, "Radius in meters of the thinnest branches it follows. Ivy stays on the trunk and the heavy limbs, and hangs where it runs off them.", "hold")

    # ------------------------------------------------------------- shoots in the air
    loose: float = P(0.012, 0.0, 1.0, "Share of side shoots that let go of the support and hang or stand out from it.", "air")
    loose_length: float = P(0.35, 0.0, 6.0, "Length in meters that a loose shoot reaches over the years.", "air")
    stiff: float = P(0.18, 0.03, 3.0, "Length in meters over which a loose shoot bends over under its own weight. 0.15 hangs like a curtain, 1 arches out.", "air")
    bush: float = P(0.7, 0.0, 2.0, "Length in meters of the self-supporting flowering shoots that some climbers grow at the top, out in the light. They thicken old ivy into a bush. 0 for none.", "air")
    bush_from: float = P(11.0, 0.0, 60.0, "Age in years at which the first of them appear.", "air")

    # ------------------------------------------------------------------------ stems
    tip_radius: float = P(0.0012, 0.0003, 0.01, "Radius in meters of a stem at its growing tip.", "stems")
    girth: float = P(0.1, 0.0, 2.0, "Wood laid down for every square meter of leaf in a year, in square centimeters of stem. This is what makes old stems thick: raise it if a 40-year-old ivy still has stems like string.", "stems")
    fuse: float = P(0.5, 0.0, 1.0, "How far a stem that clings is flattened against its support and grown onto it. 0 lies on it like a hose, 0.8 is half sunk in.", "stems")
    holdfast: str = P("rootlets", doc="What is drawn between stem and support: rootlets (the brown fringe of ivy), pads (the small branched tendrils of Virginia creeper) or none.", group="stems", choices=("none", "rootlets", "pads"))

    # ----------------------------------------------------------------------- leaves
    internode: float = P(0.036, 0.01, 0.4, "Distance in meters between leaves along a shoot.", "leaves")
    evergreen: bool = P(True, doc="True keeps every leaf for leaf_life years; false drops all of them each autumn.", group="leaves")
    leaf_life: float = P(2.7, 0.5, 8.0, "Years a leaf lives on an evergreen. More gives a deeper coat of leaves.", "leaves")
    spurs: float = P(0.8, 0.0, 1.0, "Share of the old leaf places that carry leaves again in later years, on short side shoots. What keeps an old wall covered.", "leaves")
    spur_life: float = P(40.0, 1.0, 60.0, "Years such a place stays alive, on average.", "leaves")
    spur_leaves: int = P(3, 1, 6, "Leaves at such a place.", "leaves")
    stalk: float = P(0.85, 0.1, 3.0, "Leaf stalks compared with the length of the blade. Long stalks bring every leaf out into the light and close the cover.", "leaves")
    tilt: float = P(0.45, 0.0, 1.0, "How far leaves turn from the support toward the light. 0 lies flat against the wall, 1 faces the brightest sky.", "leaves")
    hang: float = P(0.6, 0.0, 1.0, "How strongly leaf tips point down, as on a tiled roof. 0 lets them point anywhere.", "leaves")
    stand: float = P(0.2, 0.0, 1.0, "How far leaves stand away from the support. 0 lies along it, 0.8 points outward, as the long feathery leaves of wisteria do.", "leaves")
    disorder: float = P(0.35, 0.0, 1.5, "Random turn of each leaf. Raise it if the cover looks combed.", "leaves")
    size_variation: float = P(0.22, 0.0, 0.6, "Random spread of leaf size.", "leaves")

    # ---------------------------------------------------------------------- flowers
    flowers: str = P("none", doc="racemes: long hanging clusters of pea flowers in spring, for wisteria.", group="flowers", choices=("none", "racemes"))
    flowers_from: float = P(5.0, 0.0, 40.0, "Age in years at which it first flowers.", "flowers")
    flowering: float = P(0.5, 0.0, 1.0, "Share of the older leaf places that carry a flower cluster.", "flowers")
    flower_length: float = P(0.24, 0.03, 1.0, "Length of a flower cluster in meters.", "flowers")

    # ------------------------------------------------------------------------- year
    calendar: str = P("ivy", doc="When it grows, turns and sheds: ivy (evergreen, grows from late April to September), creeper (turns early and is bare by late November), wisteria (flowers in early May with the first leaves, turns late).", group="year", choices=("ivy", "creeper", "wisteria"))

    # ------------------------------------------------------------------------ blade
    leaf_type: str = P("palmate", doc="palmate: ivy, pointed lobes that fan out from the stalk. fan: leaflets spread like a hand (Virginia creeper). pinnate: leaflets in pairs along a stalk (wisteria). simple: one blade with a midrib.", group="blade", choices=("palmate", "fan", "pinnate", "simple"))
    leaf_length: float = _leaf("leaf_length", 0.052, "Blade length in meters, without the stalk. For pinnate leaves the whole leaf. Larger leaves close the cover with fewer shoots and look coarser.")
    leaf_width: float = _leaf("leaf_width", 0.70, "Blade (or leaflet) width over its length. For ivy this and the next three shape the plain leaves of its flowering shoots.")
    widest: float = _leaf("widest", 0.34)
    base_point: float = _leaf("base_point", 0.62)
    fullness: float = _leaf("fullness", 2.0)
    tip_point: float = _leaf("tip_point", 0.6)
    plain_tip: float = P(1.25, 0.3, 2.5, "Palmate leaves: tip_point of the plain leaves that old ivy bears on its flowering shoots.", "blade")
    heart: float = _leaf("heart", 0.0)
    lobe_spread: float = _leaf("lobe_spread", 205.0)
    basal_length: float = _leaf("basal_length", 0.60)
    sinus: float = _leaf("sinus", 0.72)
    teeth: int = _leaf("teeth", 0)
    tooth_depth: float = _leaf("tooth_depth", 0.02)
    leaflets: int = _leaf("leaflets", 5, "Pinnate leaves: pairs of leaflets.")
    leaflet_length: float = _leaf("leaflet_length", 1.0)
    fold: float = _leaf("fold", 0.07)
    curl: float = _leaf("curl", 0.35)
    roll: float = _leaf("roll", 0.30)
    ruffle: float = _leaf("ruffle", 0.012)
    droop: float = _leaf("droop", 0.35, "Pinnate leaves: how far the stalk that carries the leaflets bends down.")
    stalk_width: float = _leaf("stalk_width", 0.0014)

    # ------------------------------------------------------------------------ color
    leaf_color: str = _leaf("leaf_color", "#3b5230", group="color")
    spring_color: str = _leaf("spring_color", "#8aa653", group="color")
    autumn_colors: list = P([], doc="Autumn colors from hex colors. Each leaf takes one. An empty list keeps leaves green.", group="color")
    underside_color: str = _leaf("underside_color", "#8a9c6c", "Color of the underside.", "color")
    underside: float = _leaf("underside", 0.7, group="color")
    color_variation: float = _leaf("color_variation", 0.9, "Difference in brightness and hue between leaves. 0 looks artificial.", "color")
    translucency: float = _leaf("translucency", 0.22, "Share of light that passes through a leaf. Thin leaves (Virginia creeper) 0.45, leathery ones (ivy) 0.22.", "color")
    glow: float = _leaf("glow", 2.1, group="color")
    gloss: float = _leaf("gloss", 0.62, "Shine of the upper side. 0.2 matte, 0.6 the leather of ivy.", "color")
    veins: float = _leaf("veins", 5.0, group="color")
    vein_slope: float = _leaf("vein_slope", 0.9, group="color")
    vein_width: float = _leaf("vein_width", 0.011, group="color")
    vein_color: str = _leaf("vein_color", "#b9c79a", group="color")
    vein_contrast: float = _leaf("vein_contrast", 0.62, group="color")
    stalk_color: str = _leaf("stalk_color", "#7d7a4e", "Color of the leaf stalks.", "color")
    petal_color: str = _leaf("petal_color", "#c4b1dc", group="color")
    petal_base_color: str = _leaf("petal_base_color", "#ece6f1", group="color")

    # ------------------------------------------------------------------------- bark
    shoot_color: str = _bark("shoot_color", "#525235")
    shoot_radius: float = _bark("shoot_radius", 0.0035, "Stem radius in meters at which the shoot color has given way to skin.")
    skin_color: str = _bark("skin_color", "#7c7365", "Main color of the smooth bark on young stems.")
    skin_color2: str = _bark("skin_color2", "#695f52")
    stripes: float = _bark("stripes", 0.0, "Pale streaks that run along the stem.")
    lenticels: float = _bark("lenticels", 0.1)
    lenticel_width: float = _bark("lenticel_width", 0.012)
    lenticel_height: float = _bark("lenticel_height", 0.0025)
    crust: str = _bark("crust", "furrowed", "Build of the bark of old stems: none (the skin lasts for life), furrowed (ridges), fibrous (long strips), plated or netted.")
    crust_start: float = _bark("crust_start", 0.008, "Stem radius in meters at which the skin begins to crack into old bark.")
    crust_full: float = _bark("crust_full", 0.035, "Stem radius in meters at which old bark covers everything.")
    crust_color: str = _bark("crust_color", "#81796c")
    crust_color2: str = _bark("crust_color2", "#6c6357")
    ridge_width: float = _bark("ridge_width", 0.02)
    ridge_length: float = _bark("ridge_length", 0.16)
    furrow_depth: float = _bark("furrow_depth", 0.006)
    lumps: float = _bark("lumps", 0.0)
    lichen: float = _bark("lichen", 0.25)
    algae: float = _bark("algae", 0.2)


def foliage(p: ClimberParams, detail: str = "medium", plain: bool = False) -> FoliageParams:
    """The leaf of a climber in the terms of the trees' leaf code. ``plain``: the one on the flowering shoots of old ivy."""
    own = {name: getattr(p, name) for name in LEAF} | {"detail": detail, "evergreen": p.evergreen, "lobes": 5 if p.leaf_type == "palmate" else 0}
    if plain:
        own.update(leaf_type="simple", lobes=0, tip_point=p.plain_tip)
    return FoliageParams(**own)


def bark(p: ClimberParams) -> dict:
    """The stems of a climber as a spec for the trees' bark."""
    from ...trees.leaf_twigs import hex_rgb

    return {name: list(hex_rgb(getattr(p, name))) if name.endswith(("color", "color2")) else getattr(p, name) for name in BARK}
