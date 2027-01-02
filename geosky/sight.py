"""Lines of sight over land: what a camera can and cannot see of something that stands on it. Needs no Blender."""

from __future__ import annotations

import numpy as np

REACH = (0.3, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def hidden_below(eye, foot, height_at, cover: float = 0.0, samples: int = 160) -> tuple[float, float]:
    """How much of something standing at ``foot`` the land hides from ``eye``.

    Returns ``(meters hidden, distance from the eye to what hides it)``; 0 meters when the foot is in view.
    ``height_at(x, y)`` gives the ground for arrays of places. ``cover`` is the height of what grows on the ground
    between the two, such as the seed heads of a hay field: a low camera on ground that rises even a little looks into
    the grass tips of the rise, and they cut off the lower part of everything behind. The answer is one of ``REACH``."""
    eye, foot = np.asarray(eye, float), np.asarray(foot, float)
    far = float(np.linalg.norm((foot - eye)[:2]))
    steps = np.linspace(0.0, 1.0, samples + 2)[1:-1]
    steps = steps[steps * far > 0.5]                  # what stands right at the lens is the camera's own business
    if not len(steps):
        return 0.0, 0.0
    hidden, where = 0.0, 0.0
    for up in REACH:
        line = eye + steps[:, None] * (foot + (0.0, 0.0, up) - eye)
        over = np.asarray(height_at(line[:, 0], line[:, 1]), float) + cover - line[:, 2]
        if over.max() <= 0.0:
            break
        hidden, where = up, float(steps[int(over.argmax())] * far)
    return hidden, where
