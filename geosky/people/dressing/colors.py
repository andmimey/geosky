"""Dyes for sewn clothes. Each row dresses one person, down to either kind of shoe."""
from dataclasses import dataclass
from random import Random

from geosky.paramset import P, ParamSet

# Linear RGB. Stripe is the ground of a pinstriped shirt.
DYES = dict(maroon=(.17, .018, .036), heather=(.41, .40, .39),
            khaki=(.385, .311, .182), army=(.095, .106, .052),
            indigo=(.022, .048, .101), washed_black=(.043, .042, .041), tobacco=(.44, .188, .046),
            ecru=(.76, .69, .56), washed_blue=(.44, .60, .73), pale_pink=(.82, .64, .63),
            black=(.014, .015, .018), charcoal=(.044, .048, .055), gray=(.18, .177, .17), navy=(.019, .035, .070),
            brown=(.064, .034, .022), tan=(.30, .128, .045), camel=(.39, .245, .122), white=(.80, .785, .75),
            blue=(.49, .64, .78), pink=(.79, .57, .57), lilac=(.62, .54, .73), pearl=(.58, .60, .62),
            stripe=(.72, .77, .80), denim=(.052, .093, .15), stone=(.46, .407, .33), sand=(.63, .54, .395),
            olive=(.108, .12, .069), sage=(.245, .315, .245), forest=(.027, .096, .069), wine=(.20, .032, .046),
            rust=(.432, .098, .046), teal=(.023, .21, .228), cobalt=(.036, .114, .48), red=(.56, .038, .029))

# Weight, name, trousers, top, leather, sneaker. A suit's coat matches its trousers.
PALETTES = {
    "tracksuit": [
        (6, "pool", "navy", "navy", "black", "white"),
        (5, "court", "forest", "forest", "brown", "white"),
        (4, "relay", "charcoal", "maroon", "black", "white"),
        (3, "lane", "navy", "cobalt", "black", "gray"),
        (3, "granite", "charcoal", "gray", "black", "black")],
    "shirt_dress": [
        (5, "juniper", "forest", "forest", "brown", "white"),
        (4, "chambray", "washed_blue", "washed_blue", "tan", "white"),
        (4, "garnet", "wine", "wine", "black", "gray"),
        (4, "midnight", "navy", "navy", "brown", "white"),
        (3, "reed", "sage", "sage", "tan", "white"),
        (2, "linen", "stone", "stone", "brown", "gray")],
    "skirt": [
        (5, "chalk", "navy", "white", "brown", "white"),
        (4, "dove", "charcoal", "lilac", "black", "gray"),
        (4, "berry", "wine", "ecru", "brown", "white"),
        (4, "seagrass", "olive", "washed_blue", "tan", "white"),
        (3, "honey", "camel", "stripe", "brown", "white"),
        (3, "silver", "gray", "pale_pink", "black", "white")],
    "hoodie": [
        (5, "fog", "army", "heather", "brown", "white"),
        (5, "coal", "khaki", "charcoal", "black", "white"),
        (4, "pine", "black", "forest", "black", "black"),
        (3, "brick", "olive", "maroon", "brown", "gray"),
        (3, "dune", "brown", "sand", "tan", "white"),
        (2, "ocean", "stone", "navy", "black", "gray")],
    "sweater": [
        (5, "oat", "indigo", "sand", "brown", "white"),
        (4, "moor", "denim", "forest", "brown", "gray"),
        (4, "heather", "washed_black", "heather", "black", "white"),
        (3, "port", "indigo", "wine", "brown", "white"),
        (3, "ink", "stone", "navy", "brown", "white"),
        (2, "bracken", "indigo", "rust", "brown", "white")],
    "suit": [
        (6, "navy", "navy", "white", "brown", "white"),
        (4, "marine", "navy", "blue", "tan", "white"),
        (2, "rose", "navy", "pink", "brown", "gray"),
        (5, "charcoal", "charcoal", "blue", "black", "gray"),
        (3, "stripe", "charcoal", "stripe", "black", "white"),
        (4, "gray", "gray", "white", "brown", "white"),
        (2, "ash", "gray", "pink", "black", "gray"),
        (3, "brown", "brown", "blue", "brown", "white"),
        (3, "black", "black", "white", "black", "black")],
    "formal": [
        (4, "ecru", "charcoal", "ecru", "brown", "white"),
        (4, "washed_blue", "gray", "washed_blue", "brown", "gray"),
        (3, "pale_pink", "navy", "pale_pink", "brown", "white"),
        (5, "white", "charcoal", "white", "black", "white"),
        (5, "blue", "navy", "blue", "brown", "white"),
        (3, "gray", "black", "pearl", "black", "gray"),
        (3, "lilac", "charcoal", "lilac", "black", "gray"),
        (3, "stripe", "navy", "stripe", "tan", "white"),
        (3, "camel", "camel", "white", "brown", "white"),
        (2, "sky", "camel", "blue", "tan", "gray")],
    "everyday": [
        (6, "indigo", "indigo", "ecru", "brown", "white"),
        (4, "washed_black", "washed_black", "white", "black", "black"),
        (4, "ecru", "ecru", "navy", "brown", "white"),
        (5, "denim", "denim", "white", "tan", "white"),
        (4, "sage", "charcoal", "sage", "black", "gray"),
        (4, "stone", "stone", "navy", "brown", "white"),
        (3, "olive", "olive", "sand", "brown", "black"),
        (3, "wine", "navy", "wine", "brown", "white"),
        (2, "rust", "denim", "rust", "tan", "gray"),
        (2, "slate", "charcoal", "gray", "black", "black"),
        (2, "teal", "black", "teal", "black", "white")],
    "streetwear": [
        (6, "olive", "army", "ecru", "brown", "white"),
        (5, "khaki", "khaki", "white", "brown", "white"),
        (5, "navy", "navy", "gray", "black", "gray"),
        (4, "sand", "olive", "sand", "tan", "white"),
        (4, "black", "black", "charcoal", "black", "black"),
        (4, "forest", "stone", "forest", "brown", "white"),
        (3, "wash", "denim", "pearl", "tan", "gray"),
        (3, "clay", "brown", "stone", "brown", "white"),
        (2, "cobalt", "charcoal", "cobalt", "black", "white"),
        (2, "rust", "black", "rust", "black", "black"),
        (2, "moss", "olive", "sage", "brown", "gray")],
    "athletic": [
        (5, "white_navy", "navy", "white", "black", "white"),
        (5, "gray_maroon", "maroon", "heather", "brown", "white"),
        (4, "teal", "navy", "teal", "black", "white"),
        (4, "gray", "black", "gray", "black", "black"),
        (3, "white", "cobalt", "white", "black", "gray"),
        (3, "red", "black", "red", "black", "white"),
        (3, "navy", "navy", "blue", "brown", "white"),
        (2, "forest", "forest", "pearl", "brown", "gray"),
        (2, "night", "charcoal", "black", "black", "black")],
}


@dataclass
class Colors(ParamSet):
    palette: str = P(None, doc="Name in the outfit's list. Otherwise draw by seed.")
    trousers: tuple = P(None, doc="Bottoms, including skirts and shorts. A dye name or linear RGB.")
    top: tuple = P(None, doc="Upper garment or whole dress. A dye name or linear RGB.")
    jacket: tuple = P(None, doc="Coat. Defaults to the trousers.")
    shoes: tuple = P(None, doc="Upper. A dye name or linear RGB.")
    folds: float = P(1., 0., 2., doc="Small folds in the finished cloth. Zero keeps the drape alone.")


def dye(value):
    if isinstance(value, str) and value in DYES:
        return DYES[value]
    if isinstance(value, (tuple, list)) and len(value) == 3 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in value):
        return tuple(value)
    raise ValueError(f"Expected a dye name or linear RGB, got {value!r}")


def choose(outfit, seed, colors=None, model="sneaker"):
    """Return material settings and the shoe upper. Accept the actual garment names too."""
    from .wardrobe import OUTFITS
    bottom, top, *_ = OUTFITS[outfit]
    values = {"palette": colors} if isinstance(colors, str) else dict(colors or {})
    for key, role in ((bottom, "trousers"), (top, "top")):
        if key in values and role != key:
            values[role] = values.pop(key)
    pick = Colors.from_dict(values)
    rows = PALETTES[outfit]
    if pick.palette is not None:
        rows = [row for row in rows if row[1] == pick.palette]
        if not rows:
            raise ValueError(f"Choose a {outfit} palette from {', '.join(r[1] for r in PALETTES[outfit])}")
    _, _, legs, upper, leather, sneaker = Random(f"{outfit}/{seed}").choices(rows, [r[0] for r in rows])[0]
    legs = legs if pick.trousers is None else pick.trousers
    upper = upper if pick.top is None else pick.top
    def fabric(value):
        rgb = dye(value)
        return dict(color=rgb, line=tuple(x * .88 for x in rgb), stripe=value == "stripe")
    cloth = {bottom: fabric(legs), top: fabric(upper)}
    if outfit == "shirt_dress":
        cloth[bottom] = fabric(upper)
        cloth[bottom]["belt"] = dye("brown" if leather != "black" else "black")
    if outfit == "athletic":
        cloth[top]["binding"] = dye(legs) if dye(legs) != dye(upper) else DYES["white"]
        cloth[bottom]["binding"] = dye(upper) if max(dye(upper)) > .3 else DYES["white"]
    if outfit == "tracksuit":
        cloth[top]["binding"] = DYES["ecru"]
    if outfit == "everyday":
        cloth[bottom]["line"] = DYES["tobacco"]
    if outfit == "suit":
        cloth[bottom]["weave"] = Random(f"weave/{seed}").choice(["plain", "herringbone", "nailhead"])
        cloth[top]["tie"] = Random(f"tie/{seed}").random() < .45
    if outfit == "suit" and pick.jacket is not None:
        cloth["jacket"] = fabric(pick.jacket)
    upper = dye(pick.shoes if pick.shoes is not None else leather if model == "leather" else sneaker)
    if outfit in ("formal", "suit", "skirt") and Random(f"belt/{seed}").random() < .5:
        cloth[bottom]["belt"] = upper
    if pick.folds != 1.:
        cloth[bottom]["folds"] = pick.folds
    return cloth, upper
