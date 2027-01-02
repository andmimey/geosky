"""Starting points for a lens and a film. All the settings of a look can be saved as JSON."""

from __future__ import annotations

from copy import deepcopy
import difflib

# Lengths here refer to a 2048-wide frame. Black and white are display
# values, grain is display RMS. The scene and display grays are both 18%.
_DEFAULTS = {
    "exposure": 0.0, "compensation": 0.0, "aspect": None, "monochrome": None,
    "lens": {"distortion": 0.0, "lateral_color": 0.0, "softness": 0.0, "corner": 0.0,
             "glare": 0.0, "spread": 0.15, "diffusion": 0.0, "threshold": 1.0,
             "vignette": 0.0, "roundness": 1.0},
    "film": {"halation": 0.0, "halation_radius": 0.006, "halation_color": [1.0, 0.35, 0.12],
             "halation_threshold": 1.0, "temperature": 0.0, "tint": 0.0,
             "curve": {"exposure": 0.0, "contrast": 1.0, "toe": 0.5, "shoulder": 0.5,
                       "latitude_low": 6.5, "latitude_high": 6.5, "black": 0.0, "white": 1.0,
                       "middle": 0.18, "crosstalk": 0.0, "color_return": 1.0},
             "saturation": 1.0, "blue_green": 1.0, "shadows": [0, 0], "highlights": [0, 0],
             "balance": 0.5, "green_hue": 0.0, "blue_hue": 0.0, "grain": 0.0, "grain_size": 1.0,
             "grain_color": 0.0, "grain_shadows": 1.0},
}


def _unknown(name, choices, path):
    nearest = difflib.get_close_matches(name, choices, n=1, cutoff=0)[0]
    raise ValueError(f"unknown {path}{name}, did you mean {path}{nearest}?")


def _merge(base, changes, path=""):
    result = deepcopy(base)
    for key, value in changes.items():
        if key not in base:
            _unknown(key, base, path)
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{path}{key} needs a dict")
            result[key] = _merge(base[key], value, path + key + ".")
        elif isinstance(value, dict):
            raise ValueError(f"{path}{key} does not take nested settings")
        else:
            result[key] = deepcopy(value)
    return result


def _look(description, base=_DEFAULTS, **changes):
    return {"description": description, **_merge(base, changes)}


# Sources and choices for these settings, following the photographic research
# notes, part 2. All pixel figures in the looks are for 2K, half the 4K values.
#
# Corner loss (2.2): the Spectrum 50 mm T2 cine lens test gives 0.5 stops
# at T5.6. Use that for print, less for corrected primes, more for the older lens.
# Scatter (2.3): Veiling Glare in High Dynamic Range Imaging, SIGGRAPH 2007.
# The notes suggest spreading 1.5% with a clean lens, 3 to 6% with an old one.
# A measured black patch in a white field does not directly give these fractions.
#
# Softness (2.5): the ITU 35 mm cinema study of 5274 gives MTF10 at 1400
# line widths per picture height on an answer print, about 0.54 pixels here.
# The digital choices use the 0.23 to 0.4 range based on the 2023 Newsshooter
# MTF comparison. Use the upper end for soft_day, with added diffusion.
# Lateral color and barrel distortion (2.6, 2.7, 2.14): the proposed 35 mm
# baseline is 0.4 pixels red to blue at 4K, or 0.10 each way here, and -0.5%.
# Leave these off the digital views to keep geometry and neutral edges intact.
#
# Halation (2.4, 2.14): 40 micrometres on a 24.9 mm gate, 0.7% red and
# 0.15% green. The older stock gets a wider, stronger return. These are
# estimates, as are the casts, crosstalk, filters and all display RMS values.
# Grain (2.9): KODAK 5207 and 5219 granularity curves and DOUBLE-X 5222
# technical data. Choose sizes within the suggested 1 to 4 pixels at 4K.
# Density RMS through a 48 micrometre aperture is not RMS on a display.
#
# Tone and color (2.10, 2.11): Cineon Grayscale Transformations and KODAK
# 2383 dye curves inform the steeper print midtones and warmer greens.
# The slope here is in display values per stop, not density gamma. Keep
# middle gray at 0.18 linear (0.461 sRGB) instead of the suggested 0.41
# signal so that the meter and every look agree. The shorter scale and
# fine grain of slide follow the FUJICHROME Velvia 50 technical data.
# The individual curves and grades are choices, not measured stock profiles.
LOOKS = {
    # Keep ordinary whites near 0.90 sRGB with a little room for reflections.
    "plain": _look("A neutral view of the light, without lens effects or grain.",
                   film=dict(curve=dict(contrast=1.08, toe=0.63, shoulder=0.42, latitude_high=3.4))),
    "natural": _look("A good prime on a digital cinema camera, with a gentle shoulder and fine noise.",
                     lens=dict(softness=0.36, corner=0.12, glare=0.015, vignette=0.35),
                     film=dict(curve=dict(contrast=1.03, toe=0.44, shoulder=0.65, crosstalk=0.035,
                                          color_return=0.85), grain=0.003)),
    "print": _look("A color negative on print film, with cool shadows, warm lights and visible grain.",
                   lens=dict(distortion=-0.5, lateral_color=0.1, softness=0.54, corner=0.2, glare=0.015, vignette=0.5),
                   film=dict(halation=0.007, halation_radius=40/24900, halation_color=[1, 0.15/0.7, 0.025],
                             green_hue=4, curve=dict(contrast=1.16, toe=0.32, shoulder=0.52,
                                                        latitude_low=6, latitude_high=7, black=0.024, white=0.985,
                                                        crosstalk=0.07, color_return=0.88),
                             saturation=1.09, shadows=[-0.021, -0.004], highlights=[0.027, 0.003],
                             grain=0.015, grain_size=1.55, grain_color=0.23)),
    "slide": _look("Fine grain and a short, steep scale, with strong blues and greens.",
                   lens=dict(softness=0.36, corner=0.14, glare=0.01, vignette=0.4),
                   film=dict(curve=dict(contrast=1.29, toe=0.17, shoulder=0.23, latitude_low=4, latitude_high=3.6,
                                        crosstalk=0.025), saturation=1.14, blue_green=1.1, grain=0.006)),
    "soft_day": _look("Open shadows, pastel color and a ceiling just below white.",
                      lens=dict(softness=0.4, corner=0.1, glare=0.02, diffusion=0.055, vignette=0.15),
                      film=dict(curve=dict(contrast=0.86, toe=0.8, shoulder=0.82, black=0.048, white=0.958,
                                           crosstalk=0.06, color_return=0.65), saturation=0.88, grain=0.003)),
    "black_and_white": _look("Panchromatic negative behind a yellow filter, printed to full black.",
                             monochrome="yellow", lens=dict(softness=0.6, corner=0.21, glare=0.018, vignette=0.5),
                             film=dict(curve=dict(contrast=1.19, toe=0.21, shoulder=0.46),
                                       grain=0.019, grain_size=1.7)),
}
LOOKS["seventies"] = _look("An older lens and faster color negative, warm and a little veiled.",
                           {k: v for k, v in LOOKS["print"].items() if k != "description"},
                           lens=dict(distortion=-0.7, lateral_color=0.22, softness=0.73, corner=0.42,
                                     glare=0.045, vignette=0.7, diffusion=0.04),
                           film=dict(temperature=14, halation=0.024, halation_radius=80/24900, saturation=0.91,
                                     curve=dict(contrast=1.01, black=0.04), grain=0.023, grain_size=2.0))


def resolve(look=None):
    """A fresh full look from a name or a dict of changes to a preset, by default natural."""
    if look is None or isinstance(look, str):
        look = {"preset": "natural" if look is None else look}
    if not isinstance(look, dict):
        raise ValueError("a look needs a name or a dict")
    name = look.get("preset", "natural")
    if not isinstance(name, str):
        raise ValueError("a look preset needs a name")
    if name not in LOOKS:
        _unknown(name, LOOKS, "look ")
    base = {k: v for k, v in LOOKS[name].items() if k != "description"}
    for key in look:
        if key not in base and key not in ("preset", "description"):
            _unknown(key, [*base, "preset", "description"], "")
    changes = {k: v for k, v in look.items() if k not in ("preset", "description")}
    return _merge(base, changes)
