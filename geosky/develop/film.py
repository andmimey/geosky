"""Light in the emulsion, the density curve, color and grain."""

from __future__ import annotations

import math

import numpy as np

from . import finish, lens
from .meter import LUMA


def halation(image, amount, radius=0.006, color=(1.0, 0.35, 0.12), threshold=1.0):
    """Return the light reflected from the film base, in linear RGB. Radius is a share of the width."""
    if not amount or radius <= 0:
        return image
    bright = np.maximum(image - threshold, 0)
    return image + lens._spread(bright, [radius * image.shape[1]]) * (amount * np.asarray(color, np.float32))


def white_balance(image, temperature=0.0, tint=0.0):
    """Linear RGB gains, keeping gray at its old luminance. Positive mireds warm it, positive tint adds magenta."""
    if not temperature and not tint:
        return image
    # Approximate the change of a thermal spectrum at representative red,
    # green and blue wavelengths. The second radiation constant is 1.4388e-2
    # metre kelvin (NIST CODATA), or 14.388 in nanometres times mireds.
    gains = np.exp(14.388 * temperature * (1/550 - 1/np.array([620, 550, 460])))
    gains[1] *= math.exp(-tint)
    return image * (gains / (gains @ LUMA)).astype(np.float32)


def blue_hue(image, degrees):
    """Turn blue toward violet in balanced linear light, or toward cyan for negative values.

    As with green_hue, 60 degrees adds the full channel difference.
    The clear sky study used 22.8 degrees, adding 0.38 of blue minus
    green to red and taking 0.08 of it from green.
    """
    if not degrees:
        return image
    blue = np.maximum(image[..., 2] - image[..., 1], 0)
    shift = blue * (degrees / 60)
    result = image.copy()
    result[..., 0] += shift
    result[..., 1] -= shift * (0.08 / 0.38)
    return result


def _bend(stops, latitude, height, slope, softness):
    """Distance from middle gray on one side of the curve, in display values.

    With x the fraction of the latitude used, let t = x / (1 - x).
    The rise is y / (1 + y), with y = m t + a t². Positive m and a keep
    it rising, starting with slope m and ending flat. Work in x even at 1.
    """
    x = (stops / latitude).clip(0, 1)
    m = slope * latitude / height
    a = 0.08 + (1 - softness)**2 * (0.5 + m * max(m - 1, 0))
    rise = x * (m * (1 - x) + a * x)
    return height * (rise / (rise + (1 - x)**2))


def respond(image, curve: dict):
    """Map scene light to display-linear RGB.

    Black and white are sRGB values. Middle is display-linear. Contrast 1
    gives the slope of a 2.2 gamma at 18 percent gray, measured per stop.
    Toe and shoulder soften the bend on either side without moving gray.
    With the defaults, for neutral light, the values are

        stops     -6.5     -4     -2      0     +2     +4    +6.5
        linear    0.000   .0066  .0415   .180   .4673  .7782   1.000
    """
    middle = float(finish.encode(curve.get("middle", 0.18)))
    black, white = curve.get("black", 0), curve.get("white", 1)
    low, high = curve.get("latitude_low", 6.5), curve.get("latitude_high", 6.5)
    slope = curve.get("contrast", 1) * math.log(2) * 0.18**(1/2.2) / 2.2
    cross = curve.get("crosstalk", 0)
    if not (0 <= black < middle < white <= 1 and min(low, high, slope) > 0 and 0 <= cross <= 0.3):
        raise ValueError("check black, middle, white, positive contrast and latitude, and crosstalk from 0 to 0.3")
    light = image * 2.0**curve.get("exposure", 0)
    if cross:
        # A share cross from each other channel leaves the mean alone
        # and multiplies every departure from the mean by 1 - 3 * cross.
        light += (light.mean(axis=-1, keepdims=True) - light) * (3 * cross)
    stops = np.log2(np.maximum(light, np.finfo(np.float32).tiny)) - math.log2(0.18)
    gamma = middle + _bend(stops, high, white-middle, slope, curve.get("shoulder", 0.5))
    gamma -= _bend(-stops, low, middle-black, slope, curve.get("toe", 0.5))
    result = finish.decode(gamma)
    restore = curve.get("color_return", 1)
    if cross and restore:
        result += (result - result.mean(axis=-1, keepdims=True)) * (restore * 3 * cross / (1 - 3 * cross))
    return result.clip(float(finish.decode(black)), float(finish.decode(white)))


def color(image, saturation=1.0, shadows=(0, 0), highlights=(0, 0), balance=0.5, green_hue=0.0, blue_green=1.0):
    """Grade sRGB values. The tone controls are warmth and magenta.
    Green hue is in degrees toward yellow, or toward cyan for negative values."""
    if saturation == blue_green == 1 and not (any(shadows) or any(highlights) or green_hue):
        return image
    luma = (image @ LUMA)[..., None]
    if blue_green != 1:
        strongest = np.max(image, axis=-1, keepdims=True)
        cool = (strongest - image[..., :1]) / np.maximum(strongest - np.min(image, axis=-1, keepdims=True), 1e-6)
        saturation = saturation * (1 + (blue_green - 1) * cool)
    result = luma + (image - luma) * saturation
    if green_hue:
        green = np.maximum(result[..., 1] - np.maximum(result[..., 0], result[..., 2]), 0)
        result[..., 0 if green_hue > 0 else 2] += green * (abs(green_hue) / 60)
    for tone, distance, span in ((shadows, balance-luma, balance), (highlights, luma-balance, 1-balance)):
        if any(tone) and span > 0:
            t = (distance / span).clip(0, 1)
            warm, magenta = tone
            shift = np.array([warm, -magenta, -warm], np.float32)
            result += (shift - shift @ LUMA) * (t*t * (3-2*t))
    return result.clip(0, 1)


# Broad band approximations for panchromatic stock and the usual lens filters.
# These weights are choices for the picture, not measured spectral responses.
_FILTERS = {"none": (0.3, 0.55, 0.15), "yellow": (0.4, 0.56, 0.04), "orange": (0.6, 0.39, 0.01),
            "red": (0.84, 0.16, 0), "green": (0.15, 0.8, 0.05)}


def monochrome(image, filter="none"):
    """Make a gray RGB print from display values, with a colored filter over the lens."""
    if filter not in _FILTERS:
        raise ValueError(f"unknown monochrome filter {filter!r}")
    gray = image @ np.array(_FILTERS[filter], np.float32)
    return np.repeat(gray[..., None], 3, axis=-1)


def grain(image, amount, size=1.0, seed=0, frame=0, color=0.5, shadows=1.0):
    """Add grain to display values. Size is the full width at half height at 2048 pixels.

    With display luma v and middle gray m, the RMS is amount times
    sqrt(1 - ((v-m)/(1-m))²) above m, and (1 - ((v-m)/m)²) ** (shadows/2)
    below it. This is a simple model of granularity falling at both ends
    of the print scale. Color is the share of variance private to each channel.
    """
    if not amount:
        return image
    rng = np.random.default_rng([seed, frame, 0])
    sigma = size * image.shape[1] / 2048 / math.sqrt(8 * math.log(2))

    def noise(n):
        field = rng.standard_normal((*image.shape[:2], n), dtype=np.float32)
        if sigma < 0.15:
            return field
        field = lens._gaussian(field, sigma)
        return field / max(float(field.std()), 1e-6) if field.size > 1 else field

    if color == 0:
        pattern = noise(1)
    elif color == 1:
        pattern = noise(3)
    else:
        pattern = math.sqrt(1-color) * noise(1) + math.sqrt(color) * noise(3)
    v = image @ LUMA
    m = float(finish.encode(0.18))
    envelope = np.where(v < m, np.maximum(0, 1 - ((v-m)/m)**2)**(shadows/2),
                        np.sqrt(np.maximum(0, 1 - ((v-m)/(1-m))**2)))
    return (image + pattern * (amount * envelope[..., None])).clip(0, 1)


def apply(image, film: dict, seed=0, frame=0, monochrome_filter=None):
    """Expose the film to linear RGB and give back sRGB values, including the grain."""
    image = halation(image, film.get("halation", 0), film.get("halation_radius", 0.006),
                     film.get("halation_color", (1, 0.35, 0.12)), film.get("halation_threshold", 1))
    image = white_balance(image, film.get("temperature", 0), film.get("tint", 0))
    image = blue_hue(image, film.get("blue_hue", 0))
    image = finish.encode(respond(image, film.get("curve", {})))
    image = color(image, film.get("saturation", 1), film.get("shadows", (0, 0)),
                  film.get("highlights", (0, 0)), film.get("balance", 0.5), film.get("green_hue", 0),
                  film.get("blue_green", 1))
    if monochrome_filter:
        image = monochrome(image, monochrome_filter)
    return grain(image, film.get("grain", 0), film.get("grain_size", 1), seed, frame,
                 0 if monochrome_filter else film.get("grain_color", 0.5), film.get("grain_shadows", 1))
