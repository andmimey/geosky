"""Read the light before it reaches the lens."""

import numpy as np

# ITU-R BT.709, luminance of linear RGB with these primaries.
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def average(image, weighting="center"):
    """Stops to put the trimmed log average at 18 percent gray. Count black as twenty stops down."""
    light = np.log2(np.maximum(image @ LUMA / 0.18, 2.0**-20))
    h, w = light.shape
    if weighting == "even":
        weights = None
    elif weighting == "center":
        x = (np.arange(w) + 0.5) / w - 0.5
        y = (np.arange(h) + 0.5) / h - 0.5
        weights = np.exp(-(x**2 + y[:, None]**2) / (2 * 0.32**2))
    elif weighting == "sky_aware":
        weights = np.ones((h, 1))
        half = h // 2
        if half:
            ground = np.median(light[-half:])
            excess = np.median(light[:half], axis=1) - ground
            weights[:half, 0] = np.where(excess > 3, np.exp2(3 - excess), 1)
        weights = np.broadcast_to(weights, light.shape)
    else:
        raise ValueError(f"unknown meter weighting {weighting!r}")
    trim = light.size // 100
    low, high = np.partition(light.ravel(), (trim, light.size-1-trim))[[trim, -1-trim]]
    keep = (light >= low) & (light <= high)
    return -float(np.average(light[keep], weights=None if weights is None else weights[keep]))


def key(image, exposure):
    """Fractions below -5 and above +3 stops from middle gray at the given exposure."""
    light = (image @ LUMA) * 2.0**exposure
    return {"below": float((light < 0.18 / 32).mean()), "above": float((light > 0.18 * 8).mean())}
