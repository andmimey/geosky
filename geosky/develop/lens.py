"""What happens to the light between the scene and the film. Radii in pixels refer to a frame 2048 wide."""

from __future__ import annotations

import math

import numpy as np


def _axes(image):
    h, w = image.shape[:2]
    return np.arange(w, dtype=np.float32) - (w-1)/2, np.arange(h, dtype=np.float32)[:, None] - (h-1)/2


def _distance(image):
    x, y = _axes(image)
    return (x*x + y*y) / max(float(x[0]**2 + y[0, 0]**2), 0.25)


def _sample(image, x, y):
    h, w = image.shape[:2]
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    i, j = x.astype(np.int32), y.astype(np.int32)
    dx, dy = x - i.astype(np.float32), y - j.astype(np.float32)
    if image.ndim == 3:
        dx, dy = dx[..., None], dy[..., None]
    k, l = np.minimum(i+1, w-1), np.minimum(j+1, h-1)
    top = image[j, i] * (1-dx) + image[j, k] * dx
    bottom = image[l, i] * (1-dx) + image[l, k] * dx
    return top * (1-dy) + bottom * dy


def distort(image, amount):
    """Radial distortion in percent at the corner. A barrel lens is negative, a pincushion positive."""
    if not amount:
        return image
    k = amount / 100
    if k <= -1/3:
        raise ValueError("distortion folds the picture at or below -33 1/3 percent")
    x, y = _axes(image)
    result = np.empty_like(image)
    # Invert r -> r(1 + k r²) for each output pixel. With barrel distortion
    # the corners come in, so enlarge the whole picture to fill the frame.
    scale = min(1, 1+k)
    corner = max(float(x[0]**2 + y[0, 0]**2), 0.25)
    for i in range(0, len(y), 128):
        rows = y[i:i+128]
        q = k * (x*x + rows*rows) / corner
        factor = np.ones_like(q)
        for _ in range(5):
            d = q * factor**2
            factor = (scale + 2*d*factor) / (1 + 3*d)
        result[i:i+128] = _sample(image, x*factor-x[0], rows*factor-y[0])
    return result


def lateral_color(image, pixels):
    """Enlarge the red and shrink the blue about the middle, by this many pixels at a corner."""
    if not pixels:
        return image
    x, y = _axes(image)
    change = pixels * len(x) / 2048 / max(math.hypot(x[0], y[0, 0]), 0.5)
    if abs(change) >= 1:
        raise ValueError("lateral color shift is larger than the frame")
    result = image.copy()
    for c, scale in ((0, 1+change), (2, 1-change)):
        result[..., c] = _sample(image[..., c], x / scale - x[0], y / scale - y[0])
    return result


def _gaussian(image, sigma):
    """A separable Gaussian in actual pixels. Reflect at the edge of the last pixel."""
    if sigma < 0.15:
        return image
    r = math.ceil(3 * sigma)
    weights = np.exp(-0.5 * (np.arange(-r, r+1) / sigma)**2)
    weights = (weights / weights.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * image.ndim
        pad[axis] = (r, r)
        extended = np.pad(image, pad, mode="symmetric").swapaxes(0, axis)
        result = np.empty_like(image)
        rows = result.swapaxes(0, axis)
        n = len(rows)
        np.multiply(extended[r:r+n], weights[r], out=rows)
        for i in range(r):
            rows += (extended[i:i+n] + extended[2*r-i:2*r-i+n]) * weights[i]
        image = result
    return image


def _half(a, axis):
    """Halve one dimension, keeping the middle of the picture fixed even at odd sizes."""
    a = a.swapaxes(0, axis)
    if len(a) == 1:
        return a.swapaxes(0, axis)
    if len(a) % 2 == 0:
        result = a[::2] + a[1::2]
        result *= 0.5
    else:
        result = a[::2] * 0.5
        result[:-1] += a[1::2] * 0.25
        result[1:] += a[1::2] * 0.25
        result[[0, -1]] += a[[0, -1]] * 0.25
    return result.swapaxes(0, axis)


def _double(a, axis, size):
    shape = list(a.shape)
    shape[axis] = size
    result = np.empty(shape, a.dtype).swapaxes(0, axis)
    a = a.swapaxes(0, axis)
    if size % 2:
        result[::2] = a
        result[1::2] = (a[1:] + a[:-1]) * 0.5
    else:
        result[0], result[-1] = a[0], a[-1]
        delta = a[1:] - a[:-1]
        delta *= 0.25
        np.add(a[:-1], delta, out=result[1:-1:2])
        np.subtract(a[1:], delta, out=result[2::2])
    return result.swapaxes(0, axis)


def _pyramid(image, radii):
    """Add the blurs at the smallest useful sizes and enlarge their sum just once per level."""
    h, w = image.shape[:2]
    if h == w == 1:
        return image * len(radii)
    coarse = [math.sqrt(r*r - 1) / 2 for r in radii if r >= 3.5]  # allow for filtering on the way down and back
    result = None
    if coarse:
        small = _half(_half(image, 0), 1)
        blurred = _pyramid(small, coarse)
        result = _double(_double(blurred, 1, w), 0, h)
    for r in radii:
        if r < 3.5:
            layer = _gaussian(image, r)
            result = layer if result is None else result + layer
    if coarse and (h % 2 or w % 2):
        # At odd sizes the end cells cover less of the picture.
        for c in range(3):
            total = result[..., c].sum(dtype=np.float64)
            if total:
                result[..., c] *= len(radii) * image[..., c].sum(dtype=np.float64) / total
    return result


def _spread(image, radii):
    result = _pyramid(image, radii)
    if len(radii) > 1:
        result *= 1 / len(radii)
    return result


def soften(image, radius, corner=0.0):
    """Gaussian softness in pixels at the center, with an extra radius at the corners."""
    if not radius and not corner:
        return image
    scale = image.shape[1] / 2048
    center = _spread(image, [radius * scale])
    if not corner:
        return center
    edge = _spread(image, [(radius + corner) * scale])
    return center + (edge - center) * _distance(image)[..., None]


def glare(image, amount, spread):
    """Scatter a fraction of the light, with about equal energy in each doubling of distance.

    A Gaussian twice as wide covers four times the area. Giving each one the same
    share of light makes the tail fall roughly as the inverse square of distance.
    """
    if not amount or spread <= 0:
        return image
    limit = image.shape[1] * spread
    radii = [min(image.shape[1] * 0.002, limit)]
    while radii[-1] < limit:
        radii.append(min(limit, radii[-1] * 2))
    veil = _spread(image, radii)
    if veil is image:
        return image
    veil -= image
    veil *= amount
    veil += image
    return veil


def diffuse(image, amount, threshold=1.0):
    """Scatter bright light into a soft glow, and a little of the remaining light into the shadows."""
    if not amount:
        return image
    source = 0.05 * image + 0.95 * np.maximum(image - threshold, 0)
    return image + amount * (_spread(source, [image.shape[1] * 0.03]) - source)


def vignette(image, stops, roundness=1.0):
    """Cosine to the fourth power, fitted to a fall of this many stops at a corner."""
    if not stops:
        return image
    r2 = _distance(image)
    if roundness != 1:
        x, y = _axes(image)
        box = np.maximum((x / max(abs(x[0]), 0.5))**2, (y / max(abs(y[0, 0]), 0.5))**2)
        r2 = roundness * r2 + (1-roundness) * box
    # cos(theta)^4 = 1 / (1 + tan(theta)^2)^2, and tan(theta) grows with radius.
    return image / (1 + (2**(stops / 2) - 1) * r2[..., None])**2


def apply(image, lens: dict):
    """Pass linear RGB through the lens, leaving out each effect whose amount is zero."""
    image = distort(image, lens.get("distortion", 0))
    image = lateral_color(image, lens.get("lateral_color", 0))
    image = soften(image, lens.get("softness", 0), lens.get("corner", 0))
    image = glare(image, lens.get("glare", 0), lens.get("spread", 0.15))
    image = diffuse(image, lens.get("diffusion", 0), lens.get("threshold", 1))
    return vignette(image, lens.get("vignette", 0), lens.get("roundness", 1))
