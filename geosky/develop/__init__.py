"""Develop scene-linear light into an 8-bit sRGB picture.

Start with float RGB in Rec.709 primaries, top row first, as in a Cycles EXR.
Exposure places the light on the scale of the film. The lens bends it,
softens it, scatters a little across the frame and shades the corners.
The film adds halation and adjusts white balance before the response curve.
Color, a possible black and white print and grain work in display values.
Finally crop, dither and round the picture for the file.

Give develop an array, or develop_file a render and the path of a PNG.
A look can be a name or a dict such as {"preset": "print", "film": {"grain": 0.01}}.
Keep the seed and change the frame to get fresh grain in a film.
"""

from __future__ import annotations

import numpy as np

from . import exr, film, finish, lens, looks, meter


def _exposure(look, reading):
    return (reading if look["exposure"] == "meter" else look["exposure"]) + look["compensation"]


def _picture(light, look, exposure, seed, frame):
    image = lens.apply(light * 2.0**exposure, look["lens"])
    image = film.apply(image, look["film"], seed, frame, look["monochrome"])
    return finish.to_bytes(finish.crop(image, look["aspect"]), seed, frame)


def develop(light, look=None, seed=0, frame=0) -> np.ndarray:
    """Develop linear RGB into a top-down array of 8-bit sRGB pixels."""
    light = np.asarray(light, np.float32)
    if light.ndim != 3 or light.shape[-1] != 3 or not light.size:
        raise ValueError("expected a nonempty height by width by 3 array of linear light")
    settings = looks.resolve(look)
    reading = meter.average(light) if settings["exposure"] == "meter" else None
    return _picture(light, settings, _exposure(settings, reading), seed, frame)


def develop_file(exr_path, png_path, look=None, seed=0, frame=0) -> dict:
    """Develop the color pass and report the look and shares at either end.

    The report always gives the reading in stops under ``meter``. Only a look
    with ``exposure="meter"`` uses that reading. The reported ``exposure`` is
    the reading or the fixed value, plus compensation, as used at the lens.
    """
    settings = looks.resolve(look)
    light = exr.color(exr.read(exr_path)).astype(np.float32, copy=False)
    reading = meter.average(light)
    exposure = _exposure(settings, reading)
    finish.save_png(png_path, _picture(light, settings, exposure, seed, frame))
    return {"look": settings, "meter": reading, "exposure": exposure, "key": meter.key(light, exposure)}
