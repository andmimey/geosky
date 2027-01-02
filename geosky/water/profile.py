"""The cross-section of a breaking wave, from the last round swell to white water. NumPy only.

A wave in water too shallow for it grows steep in front, and then its crest runs ahead of its foot. On a steep bed the crest is thrown
forward as a sheet of water, which falls as anything thrown does and closes a tube in front of the face before it lands (D. H. Peregrine,
"Breaking waves on beaches", Annual Review of Fluid Mechanics 15, 1983). On a gentle bed only its tip tumbles, and white water
slides down the front. Both end as a bore: a steep, rough step of foam that runs on. Which of them happens follows from the slope of the bed
against the steepness of the wave, the number of Iribarren (J. A. Battjes, "Surf similarity", Coastal Engineering 1974).

Everything is measured in heights of the wave. ``u`` is the place ahead of the crest at which a point of the surface rests while the
water is still, from 0 at the crest to ``AHEAD``, and ``stage`` how far the breaking has gone:

* -1, a symmetric crest; 0, the front stands upright;
* 0 to 1, the sheet is in the air; at 1 it lands in front of the foot;
* 1 to 2, it is torn into white water; from 2 on a bore.

One sheet of points can carry all of this, because a point moves forward as well as up.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

AHEAD = 2.6                  # heights of the wave ahead of the crest that the breaking moves
STAGES = np.linspace(-1.0, 2.5, 71)
PLACES = np.linspace(0.0, AHEAD, 131)
THROWS = 1.12                # heights ahead of the crest at which a sheet that is thrown far lands
FALLS = 0.86                 # share of its height that the sheet falls before it meets the water in front


def similarity(slope, height, period) -> np.ndarray:
    """Number of Iribarren: below about 0.4 waves spill, above 0.6 or so they plunge."""
    return np.asarray(slope, np.float64) / np.sqrt(np.maximum(height, 1e-3) / (9.81 * period ** 2 / (2.0 * np.pi)))


def fall_time(height) -> np.ndarray:
    """Seconds from the moment the crest is thrown until it lands."""
    return np.sqrt(2.0 * FALLS * np.maximum(height, 1e-3) / 9.81)


def round_crest(x) -> np.ndarray:
    return 1.0 / np.cosh(np.clip(x, -30.0, 30.0)) ** 2


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# Places on the front, from just below the crest to its foot: height, where it lies on a round crest, on a front that stands upright, and
# on the wall of the tube.
_Z = np.array([0.86, 0.70, 0.52, 0.34, 0.19, 0.09, 0.03])
_ROUND = np.arccosh(1.0 / np.sqrt(_Z))
_UPRIGHT = np.array([0.14, 0.17, 0.21, 0.33, 0.56, 0.92, 1.45])
_TUBE = np.array([0.02, -0.17, -0.22, -0.08, 0.28, 0.80, 1.42])
_BORE_X = np.array([0.24, 0.43, 0.55, 0.62, 0.70, 0.88, 1.30])
_BORE_Z = np.array([0.93, 0.78, 0.60, 0.40, 0.21, 0.08, 0.02])


def _line(stage: float, thrown: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The front at one stage as a line of points: how far ahead, how high, how white. ``thrown`` is 1 for a wave that plunges and 0 for one
    that spills."""
    up = _ease(stage + 1.0) * (0.72 + 0.28 * thrown)
    jet = float(np.clip(stage, 0.0, 1.0))
    wall = _ease(1.6 * jet) * thrown
    x = _ROUND + (_UPRIGHT - _ROUND) * up + (_TUBE - _UPRIGHT) * wall
    z = _Z.copy()
    far = THROWS * thrown                            # how far ahead the sheet lands
    t = np.linspace(0.0, 1.0, 15) * jet
    thick = (0.13 + 0.05 * jet) * np.clip(1.0 - np.linspace(0.0, 1.0, 15) ** 1.5, 0.0, 1.0) + 0.012
    top_x, top_z = far * t + 0.10 * up * t, 1.0 - FALLS * t ** 2
    size = np.hypot(far, 2.0 * FALLS * t) + 1e-9
    low_x, low_z = top_x - thick * 2.0 * FALLS * t / size, top_z - thick * (far / size)
    if jet * thrown < 1e-3:
        line_x, line_z = np.concatenate([[0.0], x]), np.concatenate([[1.0], z])
        white = np.zeros(line_x.size)
    else:
        # Out along the top of the sheet, back along its underside, and down the wall of the tube.
        back = slice(-2, 0, -1)
        keep = low_z[back] > z[0] - 0.9
        line_x = np.concatenate([top_x, low_x[back][keep], x])
        line_z = np.concatenate([top_z, low_z[back][keep], np.minimum(z, 0.99 - 0.9 * thick[0] * (z > 0.8))])
        tip = np.exp(-((1.0 - np.linspace(0.0, 1.0, 15)) * far * jet / 0.13)) * _ease((jet - 0.25) / 0.5)
        white = np.concatenate([tip, tip[back][keep], np.zeros(x.size)])
    # After it has landed all of this turns into a bore.
    return np.append(line_x, AHEAD), np.append(line_z, 0.0), np.append(white, 0.0)


def _even(line, arc: float, places=PLACES):
    """Values along a line at evenly laid points: by the way along it (``arc`` 1) or by how far ahead they lie (0)."""
    x, z, white = line
    way = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
    own = way / way[-1] * AHEAD
    if arc < 1.0:
        own = arc * own + (1.0 - arc) * np.maximum.accumulate(np.maximum(x, 0.0))
    own = own + 1e-9 * np.arange(own.size)
    return _smooth(np.interp(places, own, x)), _smooth(np.interp(places, own, z)), np.interp(places, own, white)


def _smooth(v):
    """Takes the corners off a line, its ends left in place."""
    for _ in range(3):
        inner = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
        v = np.concatenate([v[:1], inner, v[-1:]])
    return v


@lru_cache(maxsize=1)
def tables() -> tuple[np.ndarray, np.ndarray]:
    """For a wave that spills and for one that plunges, (stages, places, 3): how far a point has moved ahead, how high it stands and how white it is."""
    bore = (np.concatenate([[0.0], _BORE_X, [AHEAD]]), np.concatenate([[1.0], _BORE_Z, [0.0]]), np.zeros(_BORE_X.size + 2))
    bore_x, bore_z, _ = _even(bore, 1.0)
    bore_white = 1.0 - _ease((bore_x - 0.80) / 0.35)
    out = []
    for thrown in (0.0, 1.0):
        rows = []
        for stage in STAGES:
            x, z, white = _even(_line(float(min(stage, 1.0)), thrown), float(_ease(stage + 1.0)))
            torn = _ease(stage - 1.0) if thrown else _ease(stage / 1.6)
            x, z = x + (bore_x - x) * torn, z + (bore_z - z) * torn
            if thrown:
                burst = _ease((stage - 0.9) / 0.35)
                white = np.maximum(white, burst * (1.0 - _ease((x - 1.25) / 0.35)))
            else:
                # White water slides down the front from the crest.
                white = _ease((1.15 * np.clip(stage, 0.0, 2.0) / 1.5 - x) / 0.16) * _ease(stage / 0.3)
            white = white + (bore_white - white) * _ease(stage - 1.2)
            rows.append(np.stack([x - PLACES, z, white], axis=-1))
        out.append(np.stack(rows))
    return out[0], out[1]


def front(u, stage, thrown) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For points that rest ``u`` heights ahead of the crest (0 to ``AHEAD``): how far ahead they are moved, how high they stand above the
    trough, both in heights, and how white they are."""
    u, stage, thrown = np.broadcast_arrays(np.asarray(u, np.float64), stage, thrown)
    a = np.clip((stage - STAGES[0]) / (STAGES[1] - STAGES[0]), 0.0, STAGES.size - 1.000001)
    b = np.clip(u / (PLACES[1] - PLACES[0]), 0.0, PLACES.size - 1.000001)
    i, j = a.astype(np.int64), b.astype(np.int64)
    fa, fb = (a - i)[..., None], (b - j)[..., None]
    spills, plunges = (((t[i, j] * (1 - fb) + t[i, j + 1] * fb) * (1 - fa) + (t[i + 1, j] * (1 - fb) + t[i + 1, j + 1] * fb) * fa) for t in tables())
    mixed = spills + (plunges - spills) * np.clip(thrown, 0.0, 1.0)[..., None]
    return mixed[..., 0], mixed[..., 1], mixed[..., 2]
