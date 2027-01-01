"""Eight people who could walk a show: designed with named traits, not taken from anyone. NumPy only.

    from geosky.people import Model, fashion, person
    who = fashion.person("sabre")                                    # {"traits", "skin", "hair", "eyes", "expression", ...}
    identity = fashion.identity(Model(), "sabre")
    someone = person.build(model, identity, turns, look_at, who["skin"], ...)

Each has one or two bold features and is close to average in the rest, lean and tall, with the small unevenness of ``variety``.
"""
from __future__ import annotations

from . import traits
from .expression import EXPRESSIONS

#: what the eight share: small head, long neck, slim but healthy; faces lean without being hollow
WOMAN = {"height": 0.75, "head_height": -1.0, "neck_length": 1.1, "leg_length": 0.7, "neck_width": -1.9, "shoulder_width": -0.5, "waist_width": -1.5,
         "hip_width": -0.5, "belly_depth": -1.5, "chest_depth": -0.9, "jaw_width": -1.4, "cheek_width": -0.7, "nose_width": -1.0}
MAN = {"height": 1.75, "head_height": -0.3, "neck_length": 0.9, "leg_length": 0.6, "neck_width": -0.9, "shoulder_width": 1.2, "waist_width": -1.2,
       "hip_width": -0.9, "belly_depth": -1.5, "chest_depth": -0.9, "jaw_width": -0.8, "cheek_width": -0.5, "nose_width": -0.5}

MODELS = {
    # eyes far apart over high cheekbones, shaved head, full mouth
    "halo": dict(base=WOMAN, seed=11, age=23,
                 traits={"height": 0.3, "shoulder_width": 0.1, "hip_width": 0.1, "neck_length": 1.5, "eye_spacing": 2.4, "cheekbone_height": 1.3, "cheekbone_depth": 0.9, "cheek_hollow": 0.8, "nose_width": 0.5, "nose_bridge_height": -0.9,
                         "upper_lip": 1.3, "lower_lip": 1.2, "lip_depth": 1.0, "chin_width": -1.4, "eye_width": 0.9, "brow_ridge": -0.8, "eye_tilt": 0.7, "forehead_height": 0.8},
                 skin=dict(melanin=0.80, lips=0.85, blood=0.8, freckles=0.0), hair=dict(style="buzz", own_line=0.0, clip=3.0, pigment=0.97, red=0.05, bleach=0.0, density=1.5, brow_full=0.95, brow_dense=0.8, brow_arch=0.35, brow_lower=2.2, brow_inner=1.0, brow_tail=1.0),
                 aside={"blink_left": 0.02, "smile_right": 0.03}, sculpt=dict(lean=0.45, cheekbone=0.5, upper_lip=0.4, lower_lip=0.4, lip_border=0.6, cupid_bow=0.5, chin_width=-0.3),
                 eyes=dict(iris=[0.035, 0.020, 0.012])),
    # a long middle of the face, pale straight brows, thin upper lip, ears that show
    "fen": dict(base=WOMAN, seed=4, age=21,
                traits={"height": 1.3, "hip_width": -1.0, "waist_width": -1.7, "neck_length": 0.7, "shoulder_width": -0.9, "midface_length": 1.9, "nose_length": 1.2, "upper_lip": -0.9, "lower_lip": 0.2, "ear_stand_off": 1.8, "eye_spacing": 0.9, "nose_bridge_height": 0.6,
                        "cheek_hollow": 0.9, "chin_width": -1.2, "brow_tilt": -0.3, "brow_height": 0.8, "eye_width": 0.8, "nose_width": -1.4, "philtrum_length": 0.2},
                skin=dict(melanin=0.17, lips=0.6, blood=1.15, freckles=1.0), hair=dict(style="crop", length=26, sides=0.7, nape=0.6, pigment=0.34, red=0.40, brow_full=0.9, brow_dense=0.6, brow_arch=0.05, fringe=0.4),
                aside={"blink_right": 0.02, "brow_outer_up_left": 0.10}, sculpt=dict(lean=0.55, temple=0.2, eye_depth=0.3, nose_bump=0.35, nose_tip=0.5, lid_outer=0.8, lid_hood=-0.2, cupid_bow=0.3),
                 eyes=dict(iris=[0.13, 0.17, 0.18])),
    # heavy lids, a broad high cheekbone and a small pointed chin
    "kite": dict(base=WOMAN, seed=8, age=26,
                 traits={"height": 0.2, "hip_width": -0.3, "neck_length": 0.8, "shoulder_width": -1.0, "lid_hood": 1.9, "eye_tilt": 1.6, "cheek_width": 0.5, "cheekbone_height": 1.1, "jaw_width": -1.5, "chin_width": -1.2, "nose_bridge_height": -1.2, "nose_width": -0.6,
                         "upper_lip": 0.5, "lower_lip": 0.6, "brow_height": 0.7, "eye_spacing": 0.3, "brow_ridge": -0.6, "midface_length": -0.1},
                 skin=dict(melanin=0.20, lips=0.65, blood=0.7, freckles=0.1), hair=dict(style="bob", classic=True, pigment=0.95, part=0, volume=0.25, wave=0.1, layers=0.3, fall=14, red=0.1, brow_full=0.9, brow_dense=0.75, brow_arch=0.15),
                 aside={"frown": -0.06, "jaw_slack": -0.20, "smile_right": 0.03, "blink_right": 0.02}, sculpt=dict(lean=0.3, cheekbone=0.4, lid_hood=0.9, lid_outer=0.3, eye_depth=-0.3, cupid_bow=0.6, lip_border=0.4, chin_width=-0.4),
                 eyes=dict(iris=[0.05, 0.028, 0.015], fold=0.35)),
    # a strong bent nose between dark brows
    "sabre": dict(base=WOMAN, seed=6, age=34,
                  traits={"height": 1.0, "hip_width": 0.2, "waist_width": -1.1, "neck_width": -1.4, "shoulder_width": 0.2, "nose_bend": 2.4, "nose_bridge_height": 1.7, "nose_depth": 1.0, "nose_length": 0.9, "nose_width": -0.7, "face_length": 0.6, "chin_width": -0.9, "jaw_corner": 0.6,
                          "cheek_hollow": 1.0, "upper_lip": 0.5, "lower_lip": 0.8, "brow_height": 0.1, "eye_width": 1.2, "lid_hood": 0.4, "nose_lean": 0.8},
                  skin=dict(melanin=0.36, lips=0.55, blood=0.75, freckles=0.2), hair=dict(style="long", classic=True, long=120, part=4, volume=0.5, wave=0.8, pigment=0.90, brow_full=0.9, brow_dense=0.75, brow_arch=0.18, brow_inner=0.4),
                  aside={"frown": -0.06, "blink_left": 0.02}, sculpt=dict(lean=0.65, nose_bump=0.9, nose_tip=0.4, eye_depth=0.3, brow_bone=-0.3, lid_hood=0.3, lid_outer=0.4, lip_border=0.3, lower_lip=0.3),
                 eyes=dict(iris=[0.07, 0.042, 0.02])),
    # a square jaw under hollow cheeks, eyes in shadow, cropped hair
    "anvil": dict(base=MAN, seed=9, age=27,
                  traits={"height": 1.5, "waist_width": -0.8, "hip_width": -0.6, "neck_width": -1.9, "neck_length": 1.3, "shoulder_width": 1.5, "jaw_corner": 2.0, "jaw_width": -0.9, "cheek_width": -1.0, "chin_width": 0.0, "face_length": 0.8, "cheek_hollow": 2.2, "cheekbone_depth": 0.6, "cheekbone_height": 0.6, "brow_ridge": 1.2, "brow_height": 0.0,
                          "chin_depth": 0.8, "upper_lip": 0.0, "lower_lip": 0.4, "nose_bridge_height": 0.7, "nose_width": -0.6, "eye_width": 0.7, "midface_length": -0.2},
                  skin=dict(melanin=0.19, lips=0.5, blood=0.95, freckles=0.3, beard=0.5), hair=dict(style="buzz", own_line=0.0, clip=6.0, pigment=0.68, red=0.12, brow_full=0.85, brow_dense=0.65, brow_arch=0.15, brow_inner=0.4),
                  aside={"frown": -0.09, "blink_left": 0.02, "smile_right": 0.05}, sculpt=dict(lean=0.75, jaw_corner=0.2, chin_width=0.1, eye_depth=0.2, brow_bone=-0.3, lid_hood=0.4, lid_outer=0.8, larynx=0.7, lower_lip=0.3),
                 eyes=dict(iris=[0.11, 0.15, 0.16])),
    # a long narrow face on a long neck, high cheekbones, very dark skin
    "reed": dict(base=MAN, seed=13, age=22,
                 traits={"height": 2.2, "shoulder_width": 0.7, "waist_width": -1.5, "hip_width": -1.2, "face_length": 0.9, "cheek_width": -1.2, "jaw_width": -1.5, "chin_width": -1.3, "neck_length": 1.8, "cheekbone_height": 1.0, "cheekbone_depth": 0.9, "nose_width": 0.0,
                         "nose_bridge_height": -0.2, "brow_height": 0.9, "upper_lip": 1.0, "lower_lip": 1.1, "lip_depth": 1.2, "eye_tilt": 0.6, "forehead_height": 1.0, "ear_stand_off": 0.9, "cheek_hollow": 1.1},
                 skin=dict(melanin=0.90, lips=0.8, blood=0.8, freckles=0.0), hair=dict(style="coily", afro=13.0, coil=1.6, pigment=0.98, red=0.05, bleach=0.0, density=1.5, brow_full=1.0, brow_dense=0.8, brow_arch=0.15),
                 aside={"blink_right": 0.02, "smile_left": 0.03}, sculpt=dict(lean=0.75, cheekbone=0.5, upper_lip=0.5, lower_lip=0.5, lip_border=0.8, cupid_bow=0.4, eye_depth=0.3, larynx=0.7),
                 eyes=dict(iris=[0.03, 0.018, 0.011])),
    # sleepy hooded eyes, a full mouth, a high nose
    "indigo": dict(base=MAN, seed=21, age=30,
                   traits={"height": 1.2, "waist_width": -1.0, "neck_length": 1.4, "shoulder_width": 0.7, "lid_hood": 1.7, "eye_width": 1.0, "lower_lip": 1.4, "upper_lip": 0.9, "nose_bridge_height": 1.3, "nose_depth": 0.7, "nose_length": 0.6, "nose_width": 0.1, "brow_height": 0.5,
                           "jaw_corner": 0.3, "chin_width": -0.9, "cheek_hollow": 1.0, "nose_bend": 1.5, "mouth_width": 0.6, "face_length": 0.9, "jaw_width": -1.2, "eye_spacing": 0.7, "lip_depth": 0.6},
                   skin=dict(melanin=0.55, lips=0.65, blood=0.75, freckles=0.0, beard=0.5), hair=dict(style="crop", length=52, sides=0.55, nape=0.5, pigment=0.94, brow_full=1.25, brow_dense=0.75, brow_arch=0.0, tufts=0.7),
                   aside={"frown": -0.06, "blink": 0.03, "blink_left": 0.02}, sculpt=dict(lean=0.55, lid_hood=0.8, lid_outer=0.7, lid_bag=0.3, nose_bump=0.7, nose_tip=0.3, lower_lip=0.5, lip_border=0.4, larynx=0.6, chin_width=0.3),
                 eyes=dict(iris=[0.045, 0.025, 0.014])),
    # ears that stand off, a wide flat brow, forty and gray at the sides
    "salt": dict(base=MAN, seed=17, age=40,
                 traits={"height": 1.8, "waist_width": -0.9, "hip_width": -0.5, "chest_depth": -0.4, "shoulder_width": 0.6, "neck_length": 0.6, "ear_stand_off": 2.2, "nose_lean": -2.0, "nose_width": 0.4, "nose_length": 0.8, "eye_spacing": -0.3, "upper_lip": -0.8, "lower_lip": -0.2, "mouth_width": 1.0, "midface_length": 0.8,
                         "cheek_hollow": 1.3, "jaw_corner": 0.8, "brow_ridge": 0.8, "brow_tilt": -0.8, "chin_height": 0.4},
                 skin=dict(melanin=0.30, lips=0.45, blood=0.85, freckles=0.3, beard=0.45), hair=dict(style="crop", length=30, sides=0.35, pigment=0.74, gray=0.32, beard=1.5, brow_full=1.05, brow_dense=0.65, brow_arch=0.1),
                 aside={"smile_right": 0.05, "blink_left": 0.02}, sculpt=dict(lid_outer=0.8, lean=0.75, nose_lean=0.9, nose_bump=0.3, eye_depth=0.6, brow_bone=0.4, lid_bag=0.4, jaw_corner=0.3, larynx=0.8, lip_corner=0.4),
                 eyes=dict(iris=[0.10, 0.075, 0.035])),
}
#: how far the numbers nobody asked for stray from the average: enough for two halves of a face to differ a little
VARIETY = 0.5


def person(name: str) -> dict:
    """All settings of one of them, as new dicts: change what you like."""
    if name not in MODELS:
        raise ValueError(f"nobody is called {name!r}; there are {', '.join(MODELS)}")
    who = MODELS[name]
    out = {k: dict(who[k]) for k in ("skin", "hair", "eyes", "sculpt")}
    out["skin"]["aging"] = 0.  # keep the original portraits
    out["eyes"].setdefault("glare", 0.10)
    for part in ("skin", "hair"):
        out[part].setdefault("seed", who["seed"])
    expression = dict(EXPRESSIONS["blank"])                       # with what one side does more than the other
    for control, value in who["aside"].items():
        expression[control] = expression.get(control, 0.0) + value
    return {**out, "traits": {**who["base"], **who["traits"]}, "seed": who["seed"], "age": who["age"], "look": "woman" if who["base"] is WOMAN else "man",
            "expression": expression}


def identity(model, name: str):
    """GNM's identity numbers for one of them."""
    who = person(name)
    return traits.design(model, who["traits"], seed=who["seed"], variety=VARIETY)
