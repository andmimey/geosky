"""The folds of the ear that the body model leaves out: rim, groove, antihelix with its two legs, tragus and antitragus. NumPy only.

    figure = ears.fold(figure)                       # before the mesh is made

The folds are lines drawn on the side view of an ear: 0 to 1 from its front to its back edge and from lobe to top. Heights and
widths are parts of the ear's height, so they fit any person. The offsets are worked out on the unposed ear and turned with the head.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .surface import Figure, step, vertex_normals

RIM = [(.27, .90), (.40, .955), (.54, .965), (.68, .93), (.80, .86), (.90, .77), (.945, .68), (.94, .59), (.90, .50), (.83, .42), (.74, .34)]
GROOVE = [(.58, .835), (.70, .80), (.79, .745), (.845, .67), (.835, .59), (.80, .51), (.73, .43), (.64, .355), (.55, .285)]
ANTIHELIX = [(.46, .375), (.56, .43), (.63, .51), (.665, .59), (.665, .655)]
UPPER_LEG = [(.665, .655), (.65, .72), (.61, .785)]
LOWER_LEG = [(.665, .655), (.60, .685), (.52, .70), (.44, .70)]
HOLLOW = [(.50, .76), (.57, .735), (.62, .70)]                          # between the two legs
#: line, height and half width in thousandths of the ear's height (some 60 mm)
LINES = [(RIM, 24, 34), (GROOVE, -52, 34), (ANTIHELIX, 38, 36), (UPPER_LEG, 26, 30), (LOWER_LEG, 24, 26), (HOLLOW, -30, 28)]
#: the same for places: antitragus, the notch before it, the bowl, the ear hole
SPOTS = [((.40, .335), 44, 42), ((.23, .365), -28, 32), ((.40, .50), -30, 95), ((.18, .47), -22, 40)]
#: the tragus is a flap that stands out from the cheek and leans back over the ear hole: place, how far, half width and half height
TRAGUS = ((.035, .49), 115, 55, 90)


def _far(p, line):
    """Distance of points from a line of straight pieces."""
    line, best = np.asarray(line, float), np.full(len(p), np.inf)
    for a, b in zip(line, line[1:]):
        t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - a - t[:, None] * (b - a), axis=1))
    return best


def together(points, move, width):
    """Average the movement across the thin wall as well as along it."""
    p = (points - points.mean(0)) / width
    r = (p * p).sum(1)
    weights = np.exp(2 * (p @ p.T) - r[:, None] - r)
    return (weights @ move) / weights.sum(1, keepdims=True)


def offsets(rest, quads, ears, details=None) -> np.ndarray:
    """How far every vertex of the unposed body moves, in meters. ``ears`` is the mask of both."""
    v = np.asarray(rest, float)
    out, n = np.zeros_like(v), vertex_normals(v, quads)
    for side in (1, -1):
        on = np.flatnonzero(ears & (v[:, 0] * side > 0))
        p = v[on]
        front, low = p[:, 1].min() + 0.11 * np.ptp(p[:, 1]), p[:, 2].min()              # the group reaches past the ear itself
        high, deep = 0.938 * np.ptp(p[:, 2]), p[:, 1].max() - front
        scale = np.array([deep / high, 1.0])
        at = np.stack([(p[:, 1] - front) / deep, (p[:, 2] - low) / high], 1) * scale
        seen = step(n[on] @ [0.80 * side, -0.60, 0.0], -0.05, 0.40)                     # not the back of the ear
        h = np.zeros(len(on))
        for line, height, width in LINES:
            if details and line != RIM:
                height *= 1 + .43 * details.antihelix
            h += height * np.exp(-(_far(at, np.asarray(line) * scale) / (width / 1000)) ** 2)
        for i, (place, height, width) in enumerate(SPOTS):
            if details:
                height *= 1 + .47 * (details.notch if i < 2 else details.bowl)
            h += height * np.exp(-(np.linalg.norm(at - np.asarray(place) * scale, axis=1) / (width / 1000)) ** 2)
        place, height, wide, tall = TRAGUS
        d = (at - np.asarray(place) * scale) * 1000 / [wide, tall]
        flap = height * np.exp(-(d ** 2).sum(1) ** 1.5) * (n[on, 0] * side > -0.6)
        out[on] = (n[on] * (h * seen)[:, None] + flap[:, None] * [0.70 * side, 0.70, 0.0]) * high / 1000
        if details:
            # The groove can otherwise cut right through the back of the bowl.
            out[on] = together(p, out[on], max(.0024, .045 * high))
    e = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    e = np.concatenate([e, e[:, ::-1]])
    count = np.maximum(np.bincount(e[:, 0], minlength=len(v)), 1)
    around = np.stack([np.bincount(e[:, 0], out[e[:, 1], k], len(v)) / count for k in range(3)], 1)
    return 0.7 * out + 0.3 * around                                                    # no step at the edge of the group


def fold(figure: Figure, details=None) -> Figure:
    """The same person with folded ears."""
    return replace(figure, vertices=figure.vertices + offsets(figure.rest, figure.quads, figure["ears"], details) @ figure.turned())
