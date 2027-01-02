"""The eyes and lips of a person: a relaxed look, and the small wet things a real eye has around the globe. NumPy only.

    from geosky.people import Model, eyes, surface
    person = surface.Figure.from_model(Model(), identity)
    person, report = eyes.settle(person, look_at=camera)      # lids, gaze, iris: a changed copy of the person
    parts = eyes.parts(person)                                # tear strip, lid film, corner of the eye, lip film

GNM's face stares: its lids stand wide open, its eyes look straight ahead and its iris is flat. ``settle`` slides the lids over
the globe until they cover as much of the iris as asked, whoever the person is, presses in the fold of the upper lid,
turns both eyes to a point and hollows the iris. ``parts`` then builds thin surfaces on the finished face. The edge
of the lid is found on the body itself, as the line where the smooth skin meets the clear shell of the globe, so
nothing is tuned to one person. The materials and the Blender objects are in ``face.py``.

The numbers are ordinary anatomy: in a relaxed eye the upper lid covers 1 to 2 mm of the iris and the lower lid
touches it; a pupil is 2 to 4 mm wide in daylight; the strip of tears along the lower lid is a few tenths of a millimeter high.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..paramset import P, ParamSet
from .surface import MM, Figure, Nearest, even_line, fit_sphere, level_lines, step, subdivide, turn_between, unit, vertex_normals

SIDES = ("left", "right")


@dataclass
class EyeParams(ParamSet):
    upper_cover: float = P(1.7, -1.0, 5.0, "Millimeters of the iris under the upper lid, above the pupil. 1 is wide awake, 3 sleepy; below 0 white shows over the iris and the person stares.", "lids")
    lower_cover: float = P(0.4, -2.0, 3.0, "Millimeters of the iris under the lower lid. Below 0 white shows under the iris; 1 and more is a squint against the sun.", "lids")
    fold: float = P(1.0, 0.0, 2.0, "Depth of the fold in the upper lid. 0 leaves the smooth lid of the body model.", "lids")
    hood: float = P(0., 0., 1., "How far the skin hangs over the upper lid toward the temple.", "lids")
    fold_height: float = P(3.2, 1.2, 8.0, "Millimeters of lid that show between its edge and its fold, as seen from the front: 1.5 to 3 for most, more on a deep-set eye.", "lids")
    gaze: float = P(1.0, 0.0, 1.0, "How far the eyes turn from straight ahead to the point looked at. They never turn more than 22 degrees.", "gaze")
    gaze_down: float = P(0.0, -15.0, 15.0, "Degrees the eyes turn down after that.", "gaze")
    iris: list = P([0.10, 0.13, 0.09], doc="Color of the iris, linear RGB. Brown 0.13 0.075 0.035, blue 0.12 0.15 0.17.", group="globe")
    skin: float = P(0.2, 0.0, 1.0, "Melanin of the skin around: 0 pale, 1 very dark. Whites, lid edges and the corner get a little browner and duller with it, lips lose their pale rim.", "globe")
    iris_depth: float = P(0.3, 0.0, 1.0, "Millimeters the iris is hollowed toward the pupil.", "globe")
    pupil: float = P(4.0, 1.5, 8.0, "Width of the pupil as seen through the cornea, in millimeters. 3 in sun, 4 in shade, 6 at dusk.", "globe")
    veins: float = P(1.0, 0.0, 3.0, "Strength of the veins in the white. 2 is a tired eye.", "globe")
    dullness: float = P(0., 0., 1., "A yellower white, less vivid iris and softer dark rim.", "globe")
    arcus: float = P(0., 0., 1., "Pale ring around the iris in some older eyes.", "globe")
    glare: float = P(0.20, 0.0, 0.5, "How much the tear film blurs what the cornea mirrors. At 0 a horizon cuts the pupil with a ruler.", "globe")
    tears: float = P(0.36, 0.0, 1.0, "Height of the strip of tears along the lower lid, in millimeters. 0 leaves it out.", "wet")
    lid_red: float = P(0.42, 0.0, 1.0, "How red the wet edge of the lids is.", "wet")
    lid_wet: float = P(1.0, 0.0, 1.0, "How much the edge of the lids shines.", "wet")
    corner: float = P(1.0, 0.0, 1.5, "Size of the pink flesh in the inner corner. 0 leaves it out.", "wet")
    lip_color: float = P(0.42, 0.0, 1.0, "How much redder the lips are than the skin alone makes them. 1 looks painted.", "lips")
    lip_wet: float = P(1.0, 0.0, 2.0, "How much the lips shine, most toward the line between them.", "lips")
    seed: int = P(0, 0, None, "Another eye with the same settings.")
    taper: float = P(0., 0., 1., "How close the inner fold comes to the lashes as it opens toward the temple.", "lids")


@dataclass
class Sheet:
    """One thin surface to lay on the body: (V, 3) points, (F, 4) quads, values per vertex and the material it wants."""

    name: str
    material: str
    vertices: np.ndarray
    quads: np.ndarray
    values: dict = field(default_factory=dict)


@dataclass
class Lid:
    """The line the lashes of one lid grow from, inner corner first. ``out`` points away from the opening along the skin,
    ``share`` runs from 0 to 1, and ``forward``, ``up`` and ``aside`` (away from the nose) are the axes of the eye."""

    side: str
    upper: bool
    root: np.ndarray
    out: np.ndarray
    normal: np.ndarray
    share: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    aside: np.ndarray
    drawn: bool = False


@dataclass
class Parts:
    """What ``parts`` builds: ``sheets``, the four ``lids``, ``values`` for the body's own vertices, ``iris_radius`` and measures."""

    sheets: list
    lids: list
    values: dict
    iris_radius: float
    report: dict


# ---------------------------------------------------------------- the globes
@dataclass
class Globe:
    """One eyeball: center, radius of the white, direction of the gaze, and the axes across it. ``mask`` is its vertices."""

    side: str
    center: np.ndarray
    radius: float
    forward: np.ndarray
    aside: np.ndarray
    up: np.ndarray
    iris: float
    mask: np.ndarray

    def local(self, p):
        """Points as (away from the nose, up, forward) from the center."""
        return (np.asarray(p, float) - self.center) @ np.stack([self.aside, self.up, self.forward], 1)


def globes(person: Figure) -> dict:
    """Both eyeballs, measured on the body as it stands."""
    v, found = person.vertices.astype(float), {}
    for side in SIDES:
        inner = person[side + "_eye"] & person["eye_interiors"]
        center, radius = fit_sphere(v[inner & person["scleras"]])
        found[side] = center, radius, unit(v[inner & person["pupils"]].mean(0) - center), v[inner & person["irises"]] - center
    across = unit(found["left"][0] - found["right"][0])
    out = {}
    for side, sign in zip(SIDES, (1.0, -1.0)):
        center, radius, forward, iris = found[side]
        aside = unit(across * sign - (across * sign @ forward) * forward)
        up = np.cross(forward, aside) * sign
        wide = np.linalg.norm(iris - np.outer(iris @ forward, forward), axis=1).max()
        out[side] = Globe(side, center, radius, forward, aside, up, float(wide), person[side + "_eye"])
    return out


def _piece(person: Figure, globe: Globe, levels: int = 3, reach: float = 0.036):
    """The smooth surface around one eye: points, normals, quads, which quads are skin and which the clear shell, and the lid mark."""
    v = person.vertices.astype(float)
    pick = (np.linalg.norm(v - globe.center, axis=1) < reach)[person.quads].all(1)
    pick &= ~person.faces("eye_interiors")
    used, quads = np.unique(person.quads[pick], return_inverse=True)
    mark = person.marks.get("lid_fold_" + globe.side, np.full(len(v), 0.01))
    values, fine, parent = subdivide(np.column_stack([v[used], mark[used]]), quads.reshape(-1, 4), levels)
    points = values[:, :3]
    return points, vertex_normals(points, fine), fine, person.faces("skin")[pick][parent], person.faces("eye_exteriors")[pick][parent], values[:, 3]


def skin_around(person: Figure) -> dict:
    """The smooth skin around both eyes, a point every half millimeter: ``{side: (points, normals)}``. Lashes keep clear of it."""
    out = {}
    for side, globe in globes(person).items():
        points, normals, quads, skin, _, _ = _piece(person, globe, levels=2)
        used = np.unique(quads[skin])
        at = globe.local(points[used])
        used = used[(at[:, 2] > 0) & (np.linalg.norm(at, axis=1) < 0.024)]                # no lash reaches further
        out[side] = points[used], normals[used]
    return out


def _shell(points, globe: Globe):
    """The clear shell of the globe as a profile: a function from points to (radius of the shell there, own radius)."""
    p = points - globe.center
    r = np.linalg.norm(p, axis=1)
    angle = np.degrees(np.arccos(np.clip(p @ globe.forward / r, -1, 1)))
    slot = np.digitize(angle, np.arange(0, 181, 1.5))
    full = np.unique(slot)
    middle, profile = 1.5 * full - 0.75, np.array([r[slot == i].mean() for i in full])

    def at(q):
        d = q - globe.center
        own = np.linalg.norm(d, axis=1)
        return np.interp(np.degrees(np.arccos(np.clip(d @ globe.forward / np.maximum(own, 1e-9), -1, 1))), middle, profile), own
    return at


def lid_cover(person: Figure) -> dict:
    """How many millimeters of each iris lie under the upper and the lower lid, as seen from the front:
    ``{"left": (upper, lower), ...}``. Below 0 white shows between lid and iris."""
    out = {}
    for side, globe in globes(person).items():
        points, _, quads, skin, shell, _ = _piece(person, globe)
        radius, own = _shell(points[np.unique(quads[shell])], globe)(points)
        at = globe.local(points)
        seen = np.zeros(len(points), bool)
        seen[np.unique(quads[skin])] = True
        seen &= (own > radius) & (np.abs(at[:, 0]) < 0.0012) & (at[:, 2] > 0.5 * globe.radius) & (np.abs(at[:, 1]) < 0.012)
        # the opening is the widest gap; whether a point is above the pupil says nothing when the eye looks far up or down
        rows = np.sort(at[seen, 1])
        gap = np.diff(rows)
        if not len(gap) or gap.max() < 0.0010:
            raise ValueError(f"the {side} eye is closed: no opening between its lids")
        k = gap.argmax()
        out[side] = float(globe.iris - rows[k + 1]) / MM, float(globe.iris + rows[k]) / MM
    return out


# ---------------------------------------------------------------- lids, gaze and iris
def _slide_lids(person: Figure, by: dict, raised: dict | None = None, middle: dict | None = None) -> Figure:
    """Turn the lids over the globe: ``by[side]`` is (upper down, lower up) in millimeters at the middle of the opening.
    ``raised`` is how many degrees each eye looks above where it looked at rest: the lids did not turn with it. ``middle`` is the
    height of the middle of the opening over the pupil in millimeters: what lies above it goes with the upper lid."""
    v = person.vertices.astype(float).copy()
    skin = np.zeros(len(v), bool)
    skin[np.unique(person.quads[person.faces("skin")])] = True
    for side, globe in globes(person).items():
        R = globe.radius
        near = np.flatnonzero(skin & (np.linalg.norm(v - globe.center, axis=1) < 2.4 * R))
        p = globe.local(v[near])
        lift = np.degrees(np.arctan2(p[:, 1], np.maximum(p[:, 2], 1e-5)))
        is_lower = lift < (-8.0 if middle is None else np.degrees(np.arcsin(np.clip(middle[side] * MM / R, -0.8, 0.8))))
        lift = lift + (raised or {}).get(side, 0.0)
        share = np.clip(1 - ((p[:, 0] / R - 0.08) / 0.84) ** 2, 0, 1) ** 0.8 * step(p[:, 2], 0.0, 0.35 * R)       # nothing at the corners
        share *= step(np.linalg.norm(p, axis=1), 1.95 * R, 1.25 * R)       # and the brow stays: turned along, it broke into a crease
        upper, lower = (x * MM / R for x in by[side])
        turn = share * np.where(is_lower, step(lift, -62.0, -24.0) * lower, -step(lift, 62.0, 14.0) * upper)
        y = p[:, 1] * np.cos(turn) + p[:, 2] * np.sin(turn)
        z = p[:, 2] * np.cos(turn) - p[:, 1] * np.sin(turn)
        v[near] = globe.center + np.outer(p[:, 0], globe.aside) + np.outer(y, globe.up) + np.outer(z, globe.forward)
    return replace(person, vertices=v)


def _heights(person: Figure) -> dict:
    """How the skin in front of each eye lies to its clear shell: ``{side: (vertices, heights in meters, share of outer lid, globe)}``. The
    share is 1 where skin faces outward, so that it has no business inside the eye, and 0 at the corners and on the back of the lids."""
    v, out = person.vertices.astype(float), {}
    normals, skin = vertex_normals(v, person.quads), np.zeros(len(v), bool)
    skin[np.unique(person.quads[person.faces("skin")])] = True
    for side, globe in globes(person).items():
        points, _, quads, _, shell, _ = _piece(person, globe, levels=2)
        near = np.flatnonzero(skin & (np.linalg.norm(v - globe.center, axis=1) < 1.6 * globe.radius))
        radius, own = _shell(points[np.unique(quads[shell])], globe)(v[near])
        q, high = globe.local(v[near]), own - radius
        outer = step((normals[near] * unit(v[near] - globe.center)).sum(1), 0.5, 0.7) * (q[:, 2] > 0.3 * globe.radius) * (high > -2.5 * MM)
        outer *= step(np.abs(q[:, 1]), 0.0005, 0.0020) * (1 - step(np.abs(q[:, 0]), 0.007, 0.011))
        out[side] = near, high, outer, globe
    return out


def _ride(person: Figure, rest: dict) -> Figure:
    """Lids lie on the eye, also over the bulge of the cornea. Skin that was outside at ``rest`` (``_heights``) is outside again after the
    eye has turned and the lids have slid, by its old height or half a millimeter. Some heads have thin lids that lie inside the eye from
    the start: what faces outward there comes out by 0.2 mm."""
    v = person.vertices.astype(float).copy()
    for side, (near, now, _, globe) in _heights(person).items():
        was, high, outer, _ = rest[side]
        before, lid = np.full(len(v), -1.0), np.zeros(len(v))
        before[was], lid[was] = high, outer
        before, lid = before[near], lid[near]
        lack = np.where(before > 0, np.minimum(before, 0.0005) - now, lid * (0.0002 - now))
        lack = np.maximum(lack, 0) * ((v[near] - globe.center) @ globe.forward > 0)
        v[near] += unit(v[near] - globe.center) * lack[:, None]
    return replace(person, vertices=v)


def _clear(person: Figure) -> Figure:
    """The same for the smooth skin, which lies a little deeper than its vertices: where the eye still stands in front of the outer
    side of a lid, the vertices around it are lifted."""
    for _ in range(4):
        v, done = person.vertices.astype(float).copy(), True
        for side, globe in globes(person).items():
            points, normals, quads, on_skin, shell, _ = _piece(person, globe, levels=2)
            fine = np.unique(quads[on_skin])
            radius, own = _shell(points[np.unique(quads[shell])], globe)(points[fine])
            q, high = globe.local(points[fine]), own - radius
            lid = ((normals[fine] * unit(points[fine] - globe.center)).sum(1) > 0.6) & (high > -2.5 * MM) & (q[:, 2] > 0.3 * globe.radius)
            bad = lid & (high < 0) & (np.abs(q[:, 1]) > 0.0008) & (np.abs(q[:, 0]) < 0.0085)
            if not (bad & (high < -0.00005)).any():
                continue
            near, height, _, _ = _heights(person)[side]
            far = np.linalg.norm(v[near][:, None] - points[fine[bad]][None], axis=2)
            facing = height > -0.0010                                        # not the back of the lid
            lift = ((0.0001 - high[bad]) * np.exp(-(far / 0.0018) ** 2)).max(1) * facing
            v[near] += unit(v[near] - globe.center) * lift[:, None]
            done = False
        if done:
            break
        person = replace(person, vertices=v)
    return person


def _upper_edge(person: Figure, globe: Globe):
    """The edge of the upper lid as seen from the front, in the axes of the eye and smoothed: a function from ``x`` to (share of the way
    from the inner to the outer corner, height, slope there). None for an eye that is shut."""
    try:
        opening = _Opening(person, globe)
        seen = globe.iris - lid_cover(person)[globe.side][0] * MM
    except ValueError:
        return None
    x, y = opening.flat[: opening.outer + 1, :2].T
    low, high = x[0], x[-1]
    bow = np.polyfit((x - low) / (high - low), y, 4)
    bow[-1] -= max(np.polyval(bow, -low / (high - low)) - seen, 0.0)     # a thick lid touches the eyeball a millimeter behind and above its lip

    def at(q):
        u = (q - low) / (high - low)
        inside = np.clip(u, 0.0, 1.0)
        slope = np.clip(np.polyval(np.polyder(bow), inside) / (high - low), -0.9, 0.9)
        return u, np.polyval(bow, inside) + slope * (q - low - inside * (high - low)), slope
    return at


def _press_fold(person: Figure, params: EyeParams) -> Figure:
    """The fold of the upper lid: a groove beside the edge of the lid, closer to it at the inner corner and gone at both ends, and the skin
    above it hanging slightly over. Leaves the distance to the groove and how deep it is in ``marks``, where ``parts`` and the skin read it."""
    v, marks = person.vertices.astype(float).copy(), dict(person.marks)
    skin = np.zeros(len(v), bool)
    skin[np.unique(person.quads[person.faces("skin")])] = True
    at, deep, overhang = np.full(len(v), 0.01), np.zeros(len(v)), np.zeros(len(v))
    for side, globe in globes(person).items():
        R, edge = globe.radius, _upper_edge(person, globe)
        if edge is None:
            continue
        near = np.flatnonzero(skin & (np.linalg.norm(v - globe.center, axis=1) < 2.4 * R))
        p = globe.local(v[near])
        front = (np.linalg.norm(p, axis=1) > R) & (p[:, 2] > 0)
        u, line, slope = edge(p[:, 0])
        high = params.fold_height * MM * np.interp(u, [0, 0.15, 0.4, 0.75, 1.0], [0.50, 0.74, 1.0, 1.0, 0.80])
        if params.taper:
            high *= 1 + params.taper * np.interp(u, [.1, .35, .72, 1], [-.57, -.37, .27, .36])
        away = np.where(front, np.clip((p[:, 1] - line) / np.sqrt(1 + slope ** 2) - high, -0.01, 0.01), 0.01)
        ends = step(u, 0.0, 0.30) * step(u, 1.10, 0.80)
        if params.seed:
            # Fade a low crease into the inner corner before it meets the lashes.
            ends *= step(high, .0012, .0023)
        groove = params.fold * ends * np.exp(-(away / 0.0013) ** 2)
        over = params.fold * ends * np.exp(-((away - 0.0028) / 0.0019) ** 2)
        if params.seed:
            # A deep cut turns the whole plate up toward the light.
            groove *= .55
            over *= .65
        v[near] += unit(v[near] - globe.center) * (0.0008 * over - 0.0008 * groove)[:, None] - np.outer(0.0009 * over, globe.up)
        if params.hood:
            # Drape the skin above the groove, leaving the lash line free to blink.
            hood = params.hood * step(u, .22, .73) * step(u, 1.24, .94) * front
            drape = hood * step(away, -.0005, .0028) * step(away, .010, .003)
            overhang[near] = drape
            v[near] += np.outer(drape * MM, 1.35 * globe.forward - 2.1 * globe.up)
        mark = np.full(len(v), 0.01)
        mark[near] = np.where(ends > 0.02, away, 0.01)
        marks["lid_fold_" + side] = mark
        at[near[front]], deep[near] = away[front], params.fold * min(params.fold, 1.0) ** 0.5 * ends * front * step(away, -0.0065, -0.0045) * step(away, 0.0095, 0.0065)
    marks["lid_fold"] = np.column_stack([at, deep, overhang])
    return replace(person, vertices=v, marks=marks)


def aim(person: Figure, look_at=None, params: EyeParams | None = None):
    """Turn both eyes to a point (each its own way, so they converge). Returns the person and the degrees turned."""
    params = params or EyeParams()
    v, turned = person.vertices.astype(float).copy(), {}
    for side, globe in globes(person).items():
        to = globe.forward
        if look_at is not None:
            wish = unit(np.asarray(look_at, float) - globe.center)
            angle = min(np.arccos(np.clip(wish @ to, -1, 1)) * params.gaze, np.radians(22))
            to = np.cos(angle) * to + np.sin(angle) * unit(wish - (wish @ to) * to)
        to = unit(to - np.tan(np.radians(params.gaze_down)) * globe.up)
        v[globe.mask] = (v[globe.mask] - globe.center) @ turn_between(globe.forward, to).T + globe.center
        turned[side] = round(float(np.degrees(np.arccos(np.clip(to @ globe.forward, -1, 1)))), 2)
    return replace(person, vertices=v), turned


def _hollow_iris(person: Figure, depth: float) -> Figure:
    v = person.vertices.astype(float).copy()
    for globe in globes(person).values():
        pick = globe.mask & person["eye_interiors"] & person["irises"]
        r = np.linalg.norm(globe.local(v[pick])[:, :2], axis=1) / globe.iris
        v[pick] -= np.outer(depth * MM * (1 - np.clip(r, 0, 1) ** 2), globe.forward)
    return replace(person, vertices=v)


def _lower_lids(person):
    """Support the outer half of the lower lid and round the skin below its edge."""
    v = person.vertices.copy()
    for globe in globes(person).values():
        near = np.flatnonzero(person["skin"] & (np.linalg.norm(v - globe.center, axis=1) < .024))
        x, y, z = globe.local(v[near]).T / MM
        lid = step(y, -.6, -3) * step(y, -13, -6) * step(z, 3, 9)
        angle = .105 * lid * step(y, -1.4, -5.7) * np.exp(-((x - 8) / 6.4)**2)
        roll = .36 * lid * np.exp(-((y + 7) / 2.1)**2 - (x / 11)**2)
        v[near] += MM * (np.outer(angle * z, globe.up) + np.outer(roll - angle * y, globe.forward))
    row = np.flatnonzero(np.any(v != person.vertices, axis=1))
    return replace(person, vertices=v, marks=dict(person.marks, lower_rim=(row, v[row] - person.vertices[row])))


def settle(person: Figure, look_at=None, params: EyeParams | None = None):
    """Lids, gaze and iris of a person at ease: returns a changed copy and what was measured on it.

    The gaze turns first, then the lids are closed by what is missing to the covers asked for, measured, and corrected;
    an opening narrower than 5 mm is left as it is. ``look_at`` is a point in the scene, usually the camera."""
    params = params or EyeParams()
    ahead, heights = globes(person), _heights(person)
    person, turned = aim(person, look_at, params)
    raised = {side: float(np.degrees(np.arcsin(np.clip(g.forward @ ahead[side].up, -1, 1)))) for side, g in globes(person).items()}
    person = _ride(person, heights)                                     # or a lid inside the cornea is not seen
    before = lid_cover(person)
    for _ in range(5):
        cover, by, off = lid_cover(person), {}, 0.0
        for side, globe in globes(person).items():
            upper, lower = params.upper_cover - cover[side][0], params.lower_cover - cover[side][1]
            opening = 2 * globe.iris / MM - sum(cover[side])
            room = opening - 5.0
            if upper + lower > room:                                   # never close the eye by accident
                upper, lower = (x - max(0.0, upper + lower - room) / 2 for x in (upper, lower))
            by[side] = float(np.clip(upper, -1.5, 3.0)), float(np.clip(lower, -1.5, 3.0))
            off = max(off, *map(abs, by[side]))
        if off < 0.05:
            break
        person = _ride(_slide_lids(person, by, raised, {side: 0.5 * (low - up) for side, (up, low) in cover.items()}), heights)
    if params.fold > 0:
        person = _press_fold(person, params)
    person = _clear(_ride(person, heights))
    if "lip_roll" in person.marks:
        person = _lower_lids(person)
    person = _hollow_iris(person, params.iris_depth)
    rounded = lambda c: {s: tuple(round(x, 2) for x in c[s]) for s in SIDES}
    return person, {"turned_degrees": turned, "cover_before_mm": rounded(before), "cover_mm": rounded(lid_cover(person))}


# ---------------------------------------------------------------- the surfaces around one eye
def _strip(rows, closed: bool, facing) -> np.ndarray:
    """Quads between rows of points (K, N, 3), turned so that they face the way ``facing`` (3,) or (N, 3) points."""
    k, n = rows.shape[:2]
    i, j = np.meshgrid(np.arange(n if closed else n - 1), np.arange(k - 1))
    i2 = (i + 1) % n
    quads = np.stack([j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i], -1).reshape(-1, 4)
    p = rows.reshape(-1, 3)[quads]
    normal = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    facing = np.broadcast_to(facing, (n, 3))[quads[:, 0] % n]
    return quads if (normal * facing).sum() > 0 else quads[:, ::-1]


def _wave(share, rng):
    """Smooth noise from 0 to 1 along a closed line."""
    x = sum(rng.normal() / k * np.sin(2 * np.pi * (k + 1) * share + rng.uniform(0, 6.28)) for k in range(1, 5))
    return 0.5 + 0.5 * np.tanh(0.8 * x)


class _Opening:
    """The opening of one eye: the closed line where lids and globe meet, and lines on the lids at a height above the globe.

    The line runs from the inner corner over the upper lid to the outer corner and back along the lower one."""

    def __init__(self, person: Figure, globe: Globe):
        self.globe = globe
        self.points, self.normals, quads, skin, shell, self.fold = _piece(person, globe)
        self.shell = _shell(self.points[np.unique(quads[shell])], globe)
        q = quads[skin]
        self.triangles = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        radius, own = self.shell(self.points)
        self.height = np.full(len(self.points), np.nan)
        on_skin = np.unique(q)
        self.height[on_skin] = (own - radius)[on_skin]
        line, (normal,), self.length = even_line(*self._longest(self.height, 0.0), 0.12 * MM)
        x, y = globe.local(line)[:, :2].T
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0:
            line, normal = line[::-1], normal[::-1]
        start = int(globe.local(line)[:, 0].argmin())
        self.line, self.normal = np.roll(line, -start, 0), unit(np.roll(normal, -start, 0))
        self.flat = globe.local(self.line)
        self.n, self.outer = len(line), int(self.flat[:, 0].argmax())
        index = np.arange(self.n)
        self.upper = index < self.outer
        self.gap = self.length / self.n
        self.from_inner = np.minimum(index, self.n - index) * self.gap              # along the line, in meters
        self.from_outer = np.abs(index - self.outer) * self.gap
        self.share = np.where(self.upper, index / max(self.outer, 1), 1 - (index - self.outer) / max(self.n - self.outer, 1))
        self.along = index / self.n
        away = unit(self.line - globe.center)
        into = unit(np.cross(unit(np.roll(self.line, -5, 0) - np.roll(self.line, 5, 0)), away))
        self.into = into * np.sign(((self.line.mean(0) - self.line) * into).sum(1))[:, None]       # along the globe, into the opening
        self.away = away
        self.inner_corner, self.outer_corner = self.line[0], self.line[self.outer]

    def _above(self, p):
        """How far points lie above the line through both corners."""
        a, b = self.globe.local(self.inner_corner), self.globe.local(self.outer_corner)
        q = self.globe.local(p)
        return q[..., 1] - a[1] - (q[..., 0] - a[0]) * (b[1] - a[1]) / max(b[0] - a[0], 1e-6)

    def _longest(self, value, level):
        best, size = None, 0.0
        for p, normal, closed in level_lines(self.points, self.normals, self.triangles, value, level):
            length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
            if closed and length > size and ((p - self.globe.center) @ self.globe.forward).mean() > 0.35 * self.globe.radius:
                best, size = (p, [normal]), length
        if best is None:
            raise ValueError(f"the {self.globe.side} eye has no closed lid line {level / MM:g} mm above the globe")
        return best

    def on_globe(self, p, lift=0.0):
        """Points moved straight onto the clear shell, plus ``lift`` meters."""
        d = p - self.globe.center
        return self.globe.center + unit(d) * (self.shell(p)[0] + lift)[:, None]

    def climb(self, heights, lower: float = 1.0):
        """Lines at some heights above the globe, point for point beside the first one: points and normals, (K, N, 3).
        On the lower lid the heights count ``lower`` times."""
        value = self.height / (lower + (1 - lower) * step(self._above(self.points), -0.002, 0.002))
        points, normals = [self.line], [self.normal]
        for h in heights[1:]:
            p, (normal,), _ = even_line(*self._longest(value, h), 0.04 * MM)
            i = Nearest(p)(points[-1])[1][:, 0]
            points.append(p[i])
            normals.append(unit(normal[i]))
        return np.array(points), np.array(normals)

    def even(self, a, width: float = 1.2):
        """A running mean along the closed line, over ``width`` millimeters."""
        k = max(1, int(width * MM / self.gap / 2))
        w = np.hanning(2 * k + 3)[1:-1]
        a = np.concatenate([a[-k:], a, a[:k]])
        return np.column_stack([np.convolve(a[:, i], w / w.sum(), "valid") for i in range(a.shape[1])])


def _tears(o: _Opening, params: EyeParams, rng):
    """A clear hollow strip between lid and globe, the line that glints. A lid dips behind its own front edge before it
    meets the globe; the water fills that dip, so the strip starts at the crest and can be seen from the front."""
    rows, normals = o.climb(np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5]) * MM)
    reach = ((rows - o.line) * o.into).sum(2)
    w = np.exp((reach - reach.max(0)) / 0.00004)
    w /= w.sum(0)
    rise = o.even(np.maximum((reach * w).sum(0), 0)[:, None])
    lid = o.even((rows * w[..., None]).sum(0) - unit((normals * w[..., None]).sum(0)) * 0.00004)
    wide = np.where(o.upper, 0.75, 1.25) * params.tears * MM * (0.75 + 0.5 * _wave(o.along, rng))
    wide *= (1 + 0.8 * np.exp(-(o.from_inner / 0.0022) ** 2)) * (0.35 + 0.65 * step(o.from_outer, 0, 0.0025))      # a small lake inside, thin outside
    corner = o.on_globe(o.line + o.into * rise)
    globe = o.on_globe(o.line + o.into * (rise + wide[:, None]), -0.00002)
    bend = corner + 0.22 * (globe - corner) + 0.22 * (lid - corner)
    t = np.linspace(0, 1, 13)[:, None, None]
    strip = (1 - t) ** 2 * globe + 2 * t * (1 - t) * bend + t ** 2 * lid
    sheet = Sheet("tears_" + o.globe.side, "tears", strip.reshape(-1, 3), _strip(strip, True, o.away + o.normal))
    return sheet, {"tear_width_mm": [round(float(wide[m].mean()) / MM, 2) for m in (o.upper, ~o.upper)],
                   "lid_dip_mm": [round(float(rise[m].mean()) / MM, 2) for m in (o.upper, ~o.upper)]}


def _lash_line(o: _Opening, heights):
    """Where the lashes stand: on the front rim of the lid, where its edge turns from facing the eyeball to facing forward. Thick lids,
    and the inner third of most, turn late: a fixed height over the globe put the lashes behind the rim there, and they grew into the
    skin. Returns points, the way along the skin away from the opening, and normals."""
    for more in (5, 4, 3, 2, 1, 0):                                      # lines further up are not closed on every face
        try:
            rows, normals = o.climb(np.concatenate([heights, heights[-1] + 0.4 * MM * np.arange(1, more + 1)]), lower=0.7)
            break
        except ValueError:
            continue
    walked = np.concatenate([np.zeros((1, o.n)), np.linalg.norm(np.diff(rows, axis=0), axis=2).cumsum(0)])
    front = np.maximum.accumulate((normals * unit(rows - o.globe.center)).sum(2), axis=0)
    ready = np.minimum((front + 1) / 1.15, walked / 0.0006)              # 1 where it has turned, and not on the first half millimeter
    k = np.clip((ready < 1).sum(0), 1, len(rows) - 1)
    i = np.arange(o.n)
    t = ((1 - ready[k - 1, i]) / np.maximum(ready[k, i] - ready[k - 1, i], 1e-9)).clip(0, 1)[:, None]
    root = o.even(rows[k - 1, i] * (1 - t) + rows[k, i] * t, 1.6)
    nearest = Nearest(rows.reshape(-1, 3))(root)[1][:, 0]                # evening it out must not lift it off the skin or sink it
    normal = unit(o.even(normals.reshape(-1, 3)[nearest], 0.8))
    root = root + normal * ((rows.reshape(-1, 3)[nearest] - root) * normal).sum(1)[:, None]
    ahead = unit(np.roll(root, -3, 0) - np.roll(root, 3, 0))
    out = unit(np.cross(ahead, normal))
    return root, out * np.sign((out * (root - o.line.mean(0))).sum(1))[:, None], normal


def _lid_edge(o: _Opening, full=False):
    """A film over the edge of the lids, and the lines the lashes grow from.

    Measure the lower edge along the skin. Keep the full distance until the shader fades it,
    or one long step on a thick lid stretches the color down the cheek."""
    heights = np.array([0.0, 0.15, 0.35, 0.6, 0.85, 1.1, 1.4, 1.8]) * MM
    rows, normals = o.climb(heights, lower=1. if full else .7)
    walked = np.concatenate([np.zeros((1, o.n)), np.linalg.norm(np.diff(rows, axis=0), axis=2).cumsum(0)])
    done = np.maximum(heights[:, None] / heights[-1], walked / 0.0022)
    done = np.minimum(1., np.stack([o.even(d[:, None])[:, 0] for d in done]))
    if full:
        done[:, ~o.upper] = walked[:, ~o.upper] / .00185
    lifted = rows + normals * np.interp(np.arange(len(rows)), [0, 2, len(rows) - 1], [0.00002, 0.00007, 0.00008])[:, None, None]
    film = Sheet("lid_edge_" + o.globe.side, "lid_edge", lifted.reshape(-1, 3), _strip(lifted, True, normals.mean(0)),
                 {"film_t": done.ravel(), "film_s": np.tile(o.along * o.length, len(rows))})
    root, out, normal = _lash_line(o, heights)
    lids = []
    for upper in (True, False):
        pick = np.flatnonzero(o.upper) if upper else np.flatnonzero(~o.upper)[::-1]
        lids.append(Lid(o.globe.side, upper, root[pick], out[pick], normal[pick], o.share[pick], o.globe.forward, o.globe.up, o.globe.aside))
    return film, lids


def _corner(o: _Opening, size: float, rng, full=False):
    """The caruncle, a low lumpy mound of pink flesh in the inner corner, and the soft fold beside it (plica)."""
    globe, middle = o.globe, o.line.mean(0)
    near = (o.from_inner < 0.004) & (o.flat[:, 0] < o.flat[0, 0] + 0.0012)                    # the corner is blunt: take its middle
    radial = unit(o.inner_corner - globe.center)
    into = unit((middle - o.inner_corner) - ((middle - o.inner_corner) @ radial) * radial)
    at = o.on_globe((o.line[near].mean(0) + into * 0.0011 * size)[None])[0]
    if full:
        # Bring the mound clear of the overhanging skin. Leave the fold beside it thin.
        at = o.on_globe((at + .00046 * size * into)[None])[0]
    normal = unit(at - globe.center)
    e1 = unit(into - (into @ normal) * normal)
    e2 = np.cross(normal, e1)
    e2 = e2 * np.sign(e2 @ globe.up)
    a, b = np.meshgrid(np.linspace(-4.2, 2.6, 66), np.linspace(-3.4, 3.4, 66))                # millimeters: away from the nose, up
    turn = lambda: rng.uniform(0, 6)
    aw, bw = a + 0.18 * np.sin(1.9 * b + turn()), b + 0.15 * np.sin(2.3 * a + turn())
    r = np.sqrt((aw / np.where(aw < 0, 1.75, 1.35)) ** 2 + (bw / 1.55) ** 2) / size
    lumps = np.sin(3.1 * aw + 1.7 * bw + turn()) + np.sin(-2.3 * aw + 3.6 * bw + turn()) + 0.6 * np.sin(5.9 * aw + turn()) * np.sin(5.3 * bw)
    mound = 0.66 * size * np.clip(1 - (r / 1.3) ** 2, 0, 1) ** 1.7 * (1 + 0.09 * lumps)
    if full:
        mound *= 1.35
    fill = 0.36 * step(a, 0.6, -1.9)                                                          # flesh that fills the corner between the lids
    high = np.maximum(mound, fill) + 0.25 * np.minimum(mound, fill) - 0.05
    base = at + (a[..., None] * e1 + b[..., None] * e2) * MM
    rows = o.on_globe(base.reshape(-1, 3), high.ravel() * MM).reshape(base.shape)
    flesh = Sheet("caruncle_" + globe.side, "caruncle", rows.reshape(-1, 3), _strip(rows, False, normal),
                  {"local": np.column_stack([a.ravel(), b.ravel(), high.ravel()]), "flesh_h": high.ravel()})
    y, w = np.linspace(-0.0034, 0.0034, 21) * size, np.linspace(-1, 1, 11)
    inside = 1 - (y / y[-1]) ** 2
    room = -1.10 * globe.iris - 0.0006 - globe.local(at)[0]                                    # it gives way when the eye turns to the nose
    x = min(0.0021 * size, max(0.0008 * size, room)) - 0.0005 * inside[:, None] + 0.0006 * w[None]
    base = at + x[..., None] * e1 + np.broadcast_to(y[:, None], x.shape)[..., None] * e2
    ridge = (np.clip(1 - w ** 2, 0, 1) ** 1.5 * (1 + 0.35 * w))[None] * np.clip(inside, 0, 1)[:, None] ** 0.7
    rows = o.on_globe(base.reshape(-1, 3), (0.00024 * size * ridge - 0.00003).ravel()).reshape(base.shape)
    fold = Sheet("plica_" + globe.side, "plica", rows.reshape(-1, 3), _strip(rows, False, normal),
                 {"local": (rows.reshape(-1, 3) - at) / MM, "flesh_h": ridge.ravel()})
    return [flesh, fold]


def _fold_shade(o: _Opening):
    """A narrow stain in the fold of the upper lid, where the body's faces are too large to go in as deep as skin does."""
    value = np.where(np.linalg.norm(o.points - o.globe.center, axis=1) > o.globe.radius, o.fold, np.nan)

    def line_at(level):
        best, size = None, 0.0
        for p, normal, closed in level_lines(o.points, o.normals, o.triangles, value, level):
            if closed:                                                  # start at the lowest point, away from the fold
                low = int(o._above(p).argmin())
                p, normal = np.roll(p, -low, 0), np.roll(normal, -low, 0)
            x = o.globe.local(p)
            ok = (o._above(p) > 0.0022) & (x[:, 0] > o.flat[0, 0] + 0.0005) & (x[:, 0] < o.flat[o.outer, 0] + 0.001) & (x[:, 2] > 0)
            for a, b in np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])).reshape(-1, 2):
                length = np.linalg.norm(np.diff(p[a:b], axis=0), axis=1).sum()
                if b - a > 8 and length > size:
                    best, size = (p[a:b], [normal[a:b]]), length
        return best

    offsets = np.array([-0.9, -0.55, -0.25, 0.0, 0.25, 0.55, 0.9])
    lines = [line_at(x * MM) for x in offsets]
    if any(x is None for x in lines):
        return None
    middle, _, _ = even_line(*lines[3], 0.3 * MM, closed=False)
    rows = []
    for x in lines:
        p, (normal,), _ = even_line(*x, 0.05 * MM, closed=False)
        i = Nearest(p)(middle)[1][:, 0]
        rows.append(p[i] + 0.00009 * unit(normal[i]))
    rows = np.array(rows)
    n = len(middle)
    return Sheet("lid_fold_" + o.globe.side, "lid_fold", rows.reshape(-1, 3), _strip(rows, False, o.globe.forward),
                 {"fold_t": np.repeat(offsets / offsets[-1], n), "fold_s": np.tile(np.linspace(0, 1, n), len(offsets))})


# ---------------------------------------------------------------- lips
def _to_edges(points, a, b):
    """Distance of points to the nearest of some straight edges."""
    along = b - a
    t = np.clip(((points[:, None] - a) * along).sum(2) / np.maximum((along * along).sum(1), 1e-18), 0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * along), axis=2).min(1)


def lip_distances(person: Figure):
    """Per vertex, in meters: how far inside the border of the lips it lies (negative outside), and how far from the line where
    the lips meet. Vertices more than 6 cm from the mouth get 1."""
    v, quads = person.vertices.astype(float), person.quads
    lip, inside = person["upper_lip"] | person["lower_lip"], person["mouth_sock"]
    faces = quads[lip[quads].all(1) & person.faces("skin")]
    edges, count = np.unique(np.sort(np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2), 1), axis=0, return_counts=True)
    edges = edges[count == 1]
    lines_mouth = np.zeros(len(v), bool)
    lines_mouth[np.unique(quads[inside[quads].any(1)])] = True
    seam = lines_mouth[edges].all(1)
    near = np.linalg.norm(v - v[lip].mean(0), axis=1) < 0.06
    border, meet = np.ones(len(v)), np.ones(len(v))
    border[near] = _to_edges(v[near], *v[edges[~seam]].transpose(1, 0, 2))
    meet[near] = _to_edges(v[near], *v[edges[seam]].transpose(1, 0, 2))
    return np.where(lip | (inside & (meet < 0.02)), border, -border), meet


def _lip_film(person: Figure, border, meet) -> Sheet:
    """The skin of the mouth once more, to be laid just above itself: color to a crisp border, wet toward the inside."""
    keep = (np.abs(border) < 0.9) & (border > -0.008) & (~person["mouth_sock"] | (meet < 0.005))
    faces = person.quads[keep[person.quads].all(1) & person.faces("skin")]
    used, quads = np.unique(faces, return_inverse=True)
    values, quads, _ = subdivide(np.column_stack([person.vertices[used], border[used], meet[used], person.rest[used]]), quads.reshape(-1, 4), 3)
    return Sheet("lip_film", "lip_film", values[:, :3], quads, {"lip_border": values[:, 3], "lip_meet": values[:, 4], "rest": values[:, 5:8]})


# ---------------------------------------------------------------- all of it
def parts(person: Figure, params: EyeParams | None = None) -> Parts:
    """The surfaces around both eyes and on the lips of a person that ``settle`` has seen to, and the lines the lashes grow from.

    ``values`` are for the body's own vertices: ``eye_place`` (position in the eye: away from the nose, up, forward),
    ``eye_side``, ``eye_corner`` (distances to the inner and outer corner), ``lid_edge`` (1 on the edge of the lids), ``lip_border``
    and ``lip_meet``."""
    params = params or EyeParams()
    v, n = person.vertices.astype(float), len(person.vertices)
    place, corners, side_of, edge = np.zeros((n, 3)), np.ones((n, 3)), np.zeros(n), np.zeros(n)
    sheets, lids, report, radii = [], [], {}, []
    skin = np.zeros(n, bool)
    skin[np.unique(person.quads[person.faces("skin")])] = True
    for k, (side, globe) in enumerate(globes(person).items()):
        rng = np.random.default_rng([params.seed, k])
        o = _Opening(person, globe)
        report[side] = {"opening_mm": [round(float(np.ptp(o.flat[:, i])) / MM, 2) for i in (0, 1)], "globe_radius_mm": round(globe.radius / MM, 2),
                        "iris_radius_mm": round(globe.iris / MM, 2), "inner_corner": [round(float(x), 5) for x in o.inner_corner]}
        if params.tears > 0:
            sheet, sizes = _tears(o, params, rng)
            sheets.append(sheet)
            report[side].update(sizes)
        full = "lower_rim" in person.marks
        film, two = _lid_edge(o, full)
        sheets.append(film)
        if params.seed:
            for lid in two:
                lid.drawn = True
            t = film.values["film_t"].reshape(-1, o.n)
            fade = o.upper if full else slice(None)
            t[:, fade] = np.minimum(1., 1.7 * t[:, fade])
        lids += two
        if params.corner > 0:
            sheets += _corner(o, params.corner, rng, full)
        shade = _fold_shade(o) if params.fold > 0 and "lid_fold_" + side in person.marks else None
        if shade:
            sheets.append(shade)
        place[globe.mask] = globe.local(v[globe.mask])
        side_of[globe.mask] = 1.0 if side == "left" else -1.0
        corners[globe.mask, 0] = np.linalg.norm(v[globe.mask] - o.inner_corner, axis=1)
        corners[globe.mask, 1] = np.linalg.norm(v[globe.mask] - o.outer_corner, axis=1)
        near = np.flatnonzero(skin & (np.linalg.norm(v - globe.center, axis=1) < 0.03))
        edge[near] = np.maximum(edge[near], np.clip(1 - Nearest(o.line)(v[near])[0][:, 0] / 0.0022, 0, 1))
        radii.append(globe.iris)
    border, meet = lip_distances(person)
    sheets.append(_lip_film(person, border, meet))
    values = {"eye_place": place, "eye_side": side_of, "eye_corner": corners, "lid_edge": edge, "lip_border": border, "lip_meet": meet}
    return Parts(sheets, lids, values, float(np.mean(radii)), report)
