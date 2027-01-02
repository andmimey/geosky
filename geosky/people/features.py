"""Shapes on the resting head, before the lids and expressions are fitted.

    details = features.draw(seed)
    details.turn = 1.0
    figure = features.shape(model, figure, details)
    params = EyeParams.from_dict(features.eyes(seed, melanin))

Each step is about one draw's standard deviation. The ear cap follows the template even at zero.
The places and reaches below are on the template, in millimeters. Amounts are set by eye.
"""
from dataclasses import dataclass, replace
from zlib import crc32

import numpy as np

from ..paramset import P, ParamSet
from . import ears, sculpt, traits
from .surface import MM, step


@dataclass
class Features(ParamSet):
    cleft: float = P(0., 0., 2., "Dip between the two sides of the tip.", "nose")
    fit_lips: float = P(0., 0., 1., "Fit the two lips together on the drawn head.", "mouth")
    lead: float = P(0., -2., 2., "Lower lip forward through upper lip forward.", "mouth")
    antihelix: float = P(0., -2., 2., "Relief of the fork inside the ear.", "ears")
    bowl: float = P(0., -2., 2., "Depth of the ear bowl.", "ears")
    notch: float = P(0., -2., 2., "Depth of the notch above the lobe.", "ears")
    drop: float = P(0., -2., 2., "Length of the lobe.", "ears")
    curve: float = P(0., -2., 2., "Flat through round lower lid.", "lids")
    droop: float = P(0., -2., 2., "Fall of the outer lower lid.", "lids")
    profile: float = P(0., -2., 2., "A hollow bridge through straight to a hump.", "nose")
    turn: float = P(0., -2., 2., "How far the tip turns up.", "nose")
    roundness: float = P(0., -2., 2., "Narrow through broad and round at the tip.", "nose")
    nostril: float = P(0., -2., 2., "How much of the nostril shows from in front.", "nose")
    lobe: float = P(0., -2., 2., "Attached through hanging free.", "ears")
    slope: float = P(0., -2., 2., "How far the ear leans back.", "ears")
    rim: float = P(0., -2., 2., "The bow of the back of the helix.", "ears")
    peak: float = P(0., -2., 2., "Highest part of the upper lid, inside to outside.", "lids")
    arch: float = P(0., -2., 2., "How round the upper lid is.", "lids")
    hood: float = P(0., -2., 2., "Skin overhanging the crease.", "lids")
    bow: float = P(0., -2., 2., "Height of the two peaks of the upper lip.", "mouth")
    corners: float = P(0., -2., 2., "How high the corners sit at rest.", "mouth")
    groove: float = P(0., -2., 2., "Depth between the two ridges above the lip.", "mouth")
    spacing: float = P(0., -2., 2., "Distance between the pupils.", "size")
    span: float = P(0., -2., 2., "Width of the eye opening.", "size")
    tilt: float = P(0., -2., 2., "Rise of the outer corner of the eye.", "size")
    socket: float = P(0., -2., 2., "Depth of the eye in its socket.", "size")
    cheeks: float = P(0., -2., 2., "Breadth across the cheekbones.", "size")
    length: float = P(0., -2., 2., "Length of the middle face.", "size")
    bridge: float = P(0., -2., 2., "Breadth of the nasal bridge.", "size")
    flare: float = P(0., -2., 2., "Spread of the wings of the nose.", "size")
    stand: float = P(0., -2., 2., "How far the ear stands out.", "size")
    ear: float = P(0., -2., 2., "Length of the ear.", "size")
    lips: float = P(0., -2., 2., "Total height of the red of the lips.", "size")
    balance: float = P(0., -2., 2., "Upper lip height relative to lower.", "size")
    philtrum: float = P(0., -2., 2., "Distance from nose to lip.", "size")
    fullness: float = P(0., -2., 2., "How far the lips stand forward.", "size")
    fit_mouth: float = P(0., 0., 1., "Fit the width of a full mouth to the jaw when drawing both.", "size")


def _draw(seed, name):
    """One bounded draw per name, independent of the order of the fields."""
    return float(np.clip(np.random.default_rng([seed, 7123, crc32(name.encode())]).normal(), -2, 2))


# Blend tendencies, then add independent variation. From the nose out, a tapered
# fold starts low and opens. A smooth lid can still have a high or low outer corner.
#             span tilt peak arch curve hood seat   upper lower height fold taper
_EYES = np.array([
    [-.35,   0,   .3,  1.1,  1.3, -.3, -.4,   1.12, .08, 3.6, 1.,  0],  # round
    [ 1.1,  .2,  -.7, -1.1,  -.5,  .1,  .1,   1.96, 1.7, 2.6, .8, .2],  # long
    [  .2, -.3,  -.8,  -.5,   .2, 1.5,  .2,   1.92, .95, 2.1, .5, .1],  # hooded
    [   0,   0,   .2,   .2,   .6, -1., 1.4,   1.45, .45, 5.6, 1.,  0],  # deep
    [  .5,  .4,   .4,  -.4,    0, 1.1, -.6,   1.71, .85, 2.1,  0,  0],  # smooth
    [  .4,  .5,   .6,  -.2,   .3,  .2, -.2,   1.55, .55, 3.3, .9,  1],  # tapered
    [ -.1, -1.4,  -.8,   .4,   .8, -.3,  .1,   1.38, .35, 3.8, .9, .1],  # down
    [  .4, 1.5,   .8,  -.4,   .6,  .2,   0,   1.68,  .8, 2.6, .8, .6],  # up
])


def _eyes(seed):
    rng = np.random.default_rng([seed, 834])
    return rng.dirichlet([.13, .13, .12, .12, .06, .12, .1, .1]) @ _EYES


def draw(seed, variety=0.5, population=False, given=(), sculpt=None):
    """Population identities already have their own sizes. Leave named measurements alone."""
    skip = {"eye_distance": "spacing", "eye_spacing": "spacing", "eye_width": "span", "eye_tilt": "tilt", "cheek_width": "cheeks", "nose_length": "length",
            "nose_width": "flare", "nose_bridge_width": "bridge", "ear_stand_off": "stand", "ear_length": "ear",
            "lip_height": "lips", "lip_balance": "balance", "philtrum_length": "philtrum", "lip_depth": "fullness",
            "nose_bend": "profile", "nose_tip_height": "turn", "mouth_tilt": "corners", "lid_hood": "hood"}
    held = {"fit_mouth", "fit_lips"} | {skip[k] for k in given if k in skip}
    if "upper_lip" in given or "lower_lip" in given:
        held.update(("lips", "balance", "lead"))
    # A named sculpt takes the place of the matching local draw, even at zero.
    for name, fields in {"lid_hood": ("hood",), "lid_outer": ("peak", "arch"), "eye_depth": ("socket",),
                         "nose_bump": ("profile",), "nose_bridge": ("bridge",), "nose_tip": ("roundness", "cleft"),
                         "nose_wings": ("flare",), "cupid_bow": ("bow", "groove"), "lip_corner": ("corners",),
                         "upper_lip": ("lips", "balance", "lead"), "lower_lip": ("lips", "balance", "lead")}.items():
        if sculpt and name in sculpt:
            held.update(fields)
    face = Features(**{p["name"]: min(1., 2 * variety) * _draw(seed, p["name"]) for p in Features().describe()
                       if p["name"] not in held and (not population or p["group"] != "size")})
    scale = min(1., 2 * variety)
    for key, bias in zip(("span", "tilt", "peak", "arch", "curve", "hood", "socket"), _eyes(seed)):
        if key not in held and not (population and key in ("span", "tilt", "socket")):
            setattr(face, key, float(np.clip(.8 * getattr(face, key) + scale * bias, -2, 2)))
    fixed = {"mouth_width", "upper_lip", "lower_lip", "lip_height", "jaw_width", "chin_width", "lip_depth"}
    face.fit_mouth = float(not population and not fixed.intersection(given) and not (sculpt and "lip_corner" in sculpt))
    face.cleft = max(0., face.cleft)
    # A low outer corner and a sagging lower lid together read as distress.
    face.droop = min(face.droop, 2 + min(0., face.tilt))
    face.tilt = max(-1.55, face.tilt)
    # Two steep arcs and a raised lower corner can pinch the eye shut at the temple.
    pinch = step(face.arch, 1., 1.3) * step(face.curve, 0., .6) * step(-face.droop, 0., .8)
    face.arch -= .6 * pinch
    face.droop *= 1 - pinch
    face.fit_lips = float(not held.intersection({"lead", "balance", "bow", "lips", "fullness"}) and variety > 0)
    if not face.fit_lips:
        face.lead = min(face.lead, 1.2)
    low = max(-.35, face.corners)
    face.corners = low + .65 / 1.06 * step(-low, 0, .35)
    return face


def iris_depth(seed):
    return .46 + .17 * _draw(seed, "iris")


def _crowded(hood, peak):
    """How much a high outer arc and a low hood compete for the same skin."""
    return step(hood, .5, 1.5) * step(peak, 0., 1.)


def lids(seed, scale=1., fold=1.):
    """Cover is set here because settling replaces the height the head was born with."""
    span, _, _, _, _, _, _, upper, lower, height, crease, taper = _eyes(seed)
    breadth = _draw(seed, "span")
    wide = step(scale * max(breadth, .8 * breadth + span), 1.35, 1.8)
    upper += .23 * _draw(seed, "cover")
    lower += .35 * _draw(seed, "lower")
    height += .82 * _draw(seed, "height") - .46 * _draw(seed, "hood") + .9 * (fold - 1)
    crease += .31 * _draw(seed, "crease") - .14 * _draw(seed, "hood") + .78 * (fold - 1)

    def vary(base, value, low, high):
        return float(np.clip(base + scale * (value - base), low, high))
    return dict(upper_cover=vary(1.56, upper, 1.13 + .8 * wide, 1.94),
                lower_cover=vary(.49, lower, .02 + 1.17 * wide, 1.9),
                fold_height=vary(3.2, height, 2., 5.9),
                fold=vary(1., crease if crease > .27 else 0., 0., 1.2),
                taper=vary(0., taper + .22 * _draw(seed, "taper"), 0., 1.))


def eyes(seed, melanin, variety=0.5):
    """A little pigment goes with the skin. Any shade can occur on any skin."""
    rng = np.random.default_rng([seed, 9841])
    dark = rng.normal(0.2 + 2.7 * melanin, 1)
    palette = [[.15, .25, .34], [.07, .16, .23], [.082, .16, .095], [.18, .097, .029], [.105, .037, .013], [.026, .009, .005]]
    rgb = [float(np.interp(dark, [-1.4, -.55, 0, .55, 1.2, 2.5], c) * rng.uniform(.8, 1.2)) for c in zip(*palette)]
    return dict(seed=seed + 1, iris=rgb, iris_depth=iris_depth(seed), **lids(seed, min(1., 2 * variety)))


def shape(model, figure, p, bones=None):
    """Weights on the average head, in millimeters from the pupils. Move both sides together."""
    if p is None:
        return figure
    v = model.template.astype(float)
    v = (v - v[figure["pupils"]].mean(0)) / MM
    rows = np.flatnonzero((v[:, 2] > -140) & (v[:, 2] < 80) & (v[:, 1] < 155))
    x, y, z = v[rows].T
    side, x = np.sign(x), abs(x)
    dx, dy, dz = np.zeros((3, len(x)))

    def spot(a, b, c, wide, deep, high):
        return np.exp(-(((x - a) / wide)**2 + ((y - b) / deep)**2 + ((z - c) / high)**2))

    # Carry the skin at each corner with the lids.
    ball = figure["eyes"][rows]
    u = (x - 32) / 12
    lid = step(abs(u), 2, 1) * step(abs(z), 20, 6) * step(y, 23, 9) * ~ball
    dx += .74 * p.span * u * lid
    tilt = p.tilt
    if tilt < 0:
        # A socket already sloping down needs no further drop at its outer end.
        corners = np.flatnonzero(figure["eye_sockets"] & (v[:, 0] > 0))
        outer, inner = corners[v[corners, 0].argmax()], corners[v[corners, 0].argmin()]
        slope = (figure.rest[outer, 2] - figure.rest[inner, 2]) / MM
        tilt += 1.7 * step(-slope, .25, 1.) * step(-tilt, 0., .9)
    rise = tilt * u * lid
    arc = step(z, -2, 3) * step(z, 14, 6) * lid * np.maximum(0, 1 - u * u)
    # A hood already brings the fold close to the rim. Leave room for its overhang.
    outer = _crowded(p.hood, p.peak) * step(u, 0., .65)
    rise += arc * (1.9 * p.peak * u - 2.7 * p.arch * u * u) * (1 - .85 * outer)
    lower = step(z, 0, -3) * step(z, -15, -6) * lid * np.maximum(0, 1 - u * u)
    rise += lower * (3.2 * p.curve * u * u - 1.25 * p.droop * np.maximum(u, 0))
    dy += (.24 * p.curve - .26 * p.droop) * spot(33, 1, -10, 12, 10, 4) * ~ball
    dz += rise
    dy += rise * z / 13
    # A rounded lower lid on a slant needs more depth to close in an upward gaze.
    support = .5 * max(0, tilt) + .72 * min(1., max(0., p.curve)) * step(abs(tilt), .8, 1.7)
    dy -= support * spot(38, 2, -5, 10, 10, 5) * ~ball
    # Where a high outer arch meets a very round lower lid, carry its edge over the globe.
    dy -= _crowded(p.hood, p.peak) * step(p.curve, 1.5, 1.95) * spot(42, 5, -4, 7, 11, 5) * ~ball
    hood = spot(33, 0, 11, 14, 10, 5) * ~ball * (1 - outer)
    dy -= .48 * p.hood * hood
    dz -= .55 * p.hood * hood
    socket = np.sqrt((x - 31)**2 + (y - 12)**2 + z * z)
    # Share depth between the orbital rim and the globe.
    dy -= .85 * p.socket * spot(53, 11, -1, 11, 18, 22) * ~ball
    # Leave less breadth for the cheeks when the adult jaw already stands out.
    crowd = 0.
    cheeks = p.cheeks
    params = sculpt.SculptParams.from_dict(bones) if isinstance(bones, dict) else bones
    if params and cheeks > 0:
        jaw = sculpt.amounts(params)["jaw_corner"]
        broad = step(jaw, .75, 1.25) * step(cheeks, 0., .4)
        # A broad jaw leaves little room for full lips close under the nose.
        crowd = broad * step(-p.philtrum, .1, .85) * step(p.lips, 0., .45)
        cheeks *= 1 - .8 * broad
        dx -= (1.8 * broad + 1.25 * crowd) * spot(58, 46, -73, 22, 37, 30)
    dx += 2.56 * cheeks * spot(74, 54, -21, 21, 38, 46)

    # Turn the whole ear about the canal. Pull the lobe down while lifting its front attachment.
    pinna = step(x, 58, 77) * step(y, 65, 82) * step(y, 142, 114) * step(abs(z + 30), 62, 32)
    dy += .082 * p.slope * (z + 30) * pinna
    dz += (.049 * p.ear * (z + 30) - .07 * p.slope * (y - 86)) * pinna
    # The fitted head can pinch the top into a point. Follow the template arc
    # from the root, keeping the fitted height and the position of the canal.
    actual = figure.rest[rows] / MM
    for sign in (-1, 1):
        root = (side == sign) & figure["ears"][rows] & (y < 88) & (abs(z + 32) < 8)
        shift = (sign * actual[root, 0] - x[root]).mean()
        cap = (side == sign) * step(x, 70, 81) * step(y, 66, 83) * step(y, 131, 111) * step(z, -56, -24) * step(z, 29, 0)
        dx += cap * (x + shift - sign * actual[:, 0] - 3.3 * step(z, -17, -1))
    angle = .126 * p.stand
    dx += ((y - 82) * np.sin(angle) + (x - 72) * (np.cos(angle) - 1)) * pinna
    dy += ((y - 82) * (np.cos(angle) - 1) - (x - 72) * np.sin(angle)) * pinna
    dy += 1.38 * p.rim * spot(88, 108, -23, 13, 12, 14)
    dz += p.lobe * (2.5 * spot(71, 75, -56, 7, 6, 9) - 2.3 * spot(76, 87, -60, 9, 8, 9))
    dz -= 2.1 * p.drop * spot(74, 84, -61, 12, 13, 11)

    # Carry the mouth with a longer nose. Its own distance below the nose is a separate draw.
    dz -= 3.12 * p.length * spot(0, -18, -49, 42, 40, 46) * ~ball
    dy -= 2.65 * p.profile * spot(0, -23, -18, 9, 14, 11)
    # The template is scooped. A hump first fills that hollow, then rises beyond it.
    dy -= 2.25 * step(p.profile, 0, .85) * spot(0, -23, -20, 8, 14, 8)
    dx += .68 * p.bridge * spot(9, -14, -15, 6, 12, 14)
    dx += .97 * p.flare * spot(18, -13, -40, 9, 13, 10)
    tip = spot(0, -34, -37, 11, 10, 11)
    dz += 2.85 * p.turn * tip
    dy += 1.45 * p.cleft * spot(0, -35, -38, 2.7, 6, 5)
    dz += 1.25 * p.turn * spot(0, -29, -44, 5, 6, 5)
    dx += 1.55 * p.roundness * x / 7 * tip
    dy += p.roundness * (.8 * tip - .52 * spot(8, -28, -37, 5, 7, 7))
    dz += 1.15 * p.nostril * spot(9, -27, -43, 6, 5, 6)

    mouth = spot(0, -17, -72, 32, 21, 17)
    # Move both lips together. Let the extra length out above the bow and below the lower lip.
    length = 1.87 * p.philtrum
    if length < 0:
        marks = traits.landmarks(model)["philtrum_length"]
        gap = sum(s * figure.rest[r, a].mean() for r, a, s in marks) / MM
        length += step(gap, 15, 11) * step(-length, 0, 1) * (1 - length)
        length += 1.5 * crowd * step(gap + length, 15, 13)
    dz -= length * np.exp(-((x / 34)**2 + ((y + 17) / 21)**2)) * step(z, -49, -62) * step(z, -108, -83)
    dz += .17 * p.lips * (z + 71) * mouth
    dz -= .57 * p.balance * spot(0, -20, -71, 18, 14, 5)
    dy -= 2.25 * p.fullness * spot(0, -21, -72, 20, 11, 11)
    dy -= 1.55 * (1 - p.fit_lips) * p.lead * (spot(0, -22, -66, 18, 10, 6) - spot(0, -21, -76, 18, 10, 6))
    dz += 1.06 * p.corners * spot(25, -8, -72, 12, 14, 13)
    bow = p.bow + p.fit_lips * (.48 - .38 * p.bow)
    dz += .57 * bow * (spot(6, -22, -62, 4, 7, 5) - spot(0, -22, -63, 4, 7, 5))
    dy += .55 * p.groove * (spot(0, -20, -57, 3, 6, 6) - .55 * spot(5, -20, -57, 3, 6, 6))

    # Keep the height of full lips. Draw the corners in a little on a very wide
    # mouth, carrying the lining with them. Broaden a taper below the cheeks.
    if p.fit_mouth:
        marks = traits.landmarks(model)

        def measure(name):
            return sum(s * figure.rest[r, a].mean() for r, a, s in marks[name]) / MM

        full = step(measure("lip_height") * (1 + .17*p.lips), 15, 18)
        wide = step(measure("mouth_width"), 51, 57) * step(measure("nose_width"), 49, 46)
        narrow = step(measure("jaw_width") / measure("cheek_width"), .90, .82)
        # A short mouth can already stand well forward. Take the extra
        # fullness out of both lips and let the corners spread a little.
        small = step(measure("mouth_width"), 51, 46)
        mound = small * step(measure("lip_depth") + 1.5*p.fullness, 5.5, 8) * p.fit_mouth
        dy += 2.1 * mound * spot(0, -21, -72, 22, 13, 13)
        dx += 1.25 * mound * step(x, 0, 23) * mouth

        fit = (params.jaw_balance if params else 0.) * p.fit_mouth * full
        dx -= 1.9 * fit * wide * step(x, 0, 23) * spot(25, -8, -72, 18, 20, 15)
        dx += fit * narrow * step(x, 0, 20) * (2.6 * spot(24, 0, -106, 22, 23, 16)
                                               + 2.4 * spot(49, 36, -99, 21, 31, 17))

    if p.fit_lips:
        # Share the height between the lips. Move the seam with the bow
        # and chin of this head, carrying the lining with the free edges.
        upper, lower = figure["upper_lip"][rows], figure["lower_lip"][rows]
        up, low = upper & (x < 1), lower & (x < 1)
        # Roll the upper border out from under the philtrum.
        dy -= p.fit_lips * (.85 * spot(4, -22, -65, 14, 7, 3.5) - .35 * spot(0, -21, -59, 11, 7, 3))
        front = figure.rest[rows, 1] / MM + dy
        high = figure.rest[rows, 2] / MM + dz
        height = high[up].max() - high[low].min()
        # The old overlap hid some height, especially on thin mouths.
        # Keep their spread without taking more from a lip thinned by age.
        band = p.fit_lips * step(x, 23, 8) * step(abs(y + 20), 14, 7)
        trim = (1.15 + .12 * (17 - height)) * step(height, 7, 11.5)
        dz -= trim * band * np.clip((z + 71) / 7, -1, 1) * step(abs(z + 71), 19, 9)
        high = figure.rest[rows, 2] / MM + dz
        height = high[up].max() - high[low].min()
        share = .39 + .031 * np.tanh(p.balance + .45 * p.bow - .3 * p.lead)
        seam = high[up].max() - share * height + .45 * step(height, 9.5, 7)
        top = np.where(upper, 1., np.where(lower, 0., step(z, -73, -69)))
        shift = top * (seam - .8 - high[up].min()) + (1 - top) * (seam + .8 - high[low].max())
        dz += shift * band * step(abs(z + 70.6), 8, 1)
        # Allow for the slope from the midface to the chin.
        lead = front[low].min() - front[up].min()
        offset = 1.55 + 1.05 * np.tanh(p.lead) - lead
        dy -= offset * band * (step(z, -74, -68) - .5) * step(abs(z + 71), 19, 8)

    # Keep the two inner rows apart even when the lips thin with age.
    # Only use the inner gap to close the mouth if the visible edges were not fitted.
    if p.lips or p.balance or p.lead or p.fit_lips:
        height = figure.rest[:, 2] / MM
        height[rows] += dz
        levels = []
        for lip in ("upper_lip", "lower_lip"):
            touching = figure.quads[figure[lip][figure.quads].any(1)]
            edge = np.unique(touching)
            edge = edge[figure["mouth_sock"][edge]]
            edge = edge[np.argsort(figure.rest[edge, 0])]
            levels.append(np.interp(figure.rest[rows, 0], figure.rest[edge, 0], height[edge]))
        gap = levels[0] - levels[1]
        half = np.where(figure["upper_lip"][rows], 1., np.where(figure["lower_lip"][rows], -1., np.clip((z + 71) / 2, -1, 1)))
        repair = np.clip(gap, .6, None if p.fit_lips else 1.32) - gap
        dz += .5 * repair * half * step(x, 23, 14) * step(abs(z + 71), 13, 4) * step(abs(y + 18), 12, 5)

    # Scale the globe and the skin touching it together, so the corners can still close.
    dx[ball] = dy[ball] = dz[ball] = 0
    dy += .88 * p.socket * np.where(ball, 1, step(socket, 22, 13))
    dx += .79 * p.spacing * np.where(ball, 1, step(socket, 28, 14))
    for sign in (-1, 1):
        on = (side == sign) & (socket < 28)
        center = figure.rest[rows[ball & (side == sign)]].mean(0)
        weight = np.where(ball[on], 1, step(socket[on], 28, 15))
        growth = .048 * p.span * weight[:, None] * (figure.rest[rows[on]] - center) / MM
        dx[on] += sign * growth[:, 0]
        dy[on] += growth[:, 1]
        dz[on] += growth[:, 2]
    # The inner corner sits over the globe even in the widest eyes.
    dx += np.clip(.38 * p.span, 0, 1.5) * spot(20, 3, -2, 6, 10, 8) * ~ball
    move = np.zeros_like(v)
    move[rows] = MM * np.column_stack([side * dx, dy, dz])
    # Carry the two sides of each thin fold together. Fitting the head can
    # turn the lower lip inside out at the corner, or push the ear through itself.
    ear = step(x, 54, 67) * step(y, 62, 76) * step(y, 130, 111) * step(abs(z + 31), 45, 30)
    radius = np.sqrt((x - 23)**2 + (y + 8)**2 + (z + 72.5)**2)
    corner = step(radius, 9 + 5*p.fit_mouth, 3) * figure["skin"][rows]
    for blend, width in ((ear, .008), (corner, .003)):
        for sign in (-1, 1):
            here = (side == sign) & (blend > 0)
            ids = rows[here]
            base = model.template[ids].astype(float)
            shift = figure.rest[ids] + move[ids] - base
            change = ears.together(base, shift, width) - shift
            if blend is corner:
                # Keep the width that places the crease from nose to mouth with age.
                lip = (figure["upper_lip"] | figure["lower_lip"])[ids]
                across = sign * (base + shift)[lip, 0]
                change[:, 0] += sign * (across.max() - (across + sign * change[lip, 0]).max())
                if p.fit_mouth:
                    # Ease the pull into the cheek. Tuck the seam back a little
                    # more below than above, so the upper lip overlaps it.
                    tuck = spot(24, -8, -73.5, 4.5, 6, 3.6)
                    if p.fit_lips:
                        tuck = .32 * spot(24, -8, -73.5, 3.3, 5, 2.6)
                    change[:, 1] += MM * p.fit_mouth * tuck[here]
            move[ids] += blend[here, None] * change
    move[~(figure["skin"] | figure["eyes"] | figure["mouth_sock"])] = 0
    shaped = replace(figure, rest=figure.rest + move, vertices=figure.vertices + move @ figure.turned())
    if p.fit_lips:
        # Keep the resting roll separate from the mouth that drives a smile.
        base = shape(model, figure, replace(p, fit_lips=0., lead=min(p.lead, 1.2)), bones)
        lip = np.flatnonzero(np.any(abs(shaped.rest - base.rest) > 1e-8, axis=1))
        shaped.marks = dict(figure.marks, lip_roll=(lip, shaped.rest[lip] - base.rest[lip]))
    return shaped


def rings(seed):
    """Offset of the fibres, radius and strength of the collarette, inner edge and darkness of the limbus."""
    if not seed:
        return 0., .47, .45, .74, .85
    rng = np.random.default_rng([seed, 4079])
    return tuple(map(float, rng.uniform([0, .41, .12, .69, .53], [60, .58, .76, .9, .97])))
