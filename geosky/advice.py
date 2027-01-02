"""What a spec is likely to give away, said before anything is built.

A scene can be correct in every part and still look computed. The guide (AGENTS.md, "What makes it look real") lists
what gives it away; these are the entries of that list that can be read off a spec. Advice is not a fault. A botanical
plate wants the sun behind the camera and an empty sky, and a spec may have reasons. It is what to look at first when
the picture is meant to pass for a photograph and does not.

    from geosky import advice, spec
    for line in advice.advise(spec.normalize(my_spec)):
        print(line)

``geosky advise scene.json`` prints the same, and every build puts it into ``report["advice"]``.
"""

from __future__ import annotations

import math

from .sky import air as air_part

#: trees of one kind, from this many on, are a stand
STAND = 4
#: a stand whose ages lie within this share of the oldest is of one age
ONE_AGE = 0.15
#: the sun is behind the camera within this many degrees of its back, and in front of it beyond this many
BEHIND, AHEAD = 35.0, 110.0


def _apart(a: float, b: float) -> float:
    """Degrees between two compass bearings, 0 to 180."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _stands_at(camera: dict) -> float | None:
    """The compass bearing at which a camera stands as seen from what it looks at, or None if the spec does not say."""
    if "location" in camera and isinstance(camera.get("look_at"), (list, tuple)):
        dx, dy = camera["location"][0] - camera["look_at"][0], camera["location"][1] - camera["look_at"][1]
        return math.degrees(math.atan2(dx, dy)) % 360.0 if abs(dx) + abs(dy) > 1e-6 else None
    if "location" in camera or camera.get("along") or isinstance(camera.get("look_at"), str):
        return None
    return float(camera.get("azimuth", 20.0)) % 360.0


def _trees(spec: dict) -> list[str]:
    out = []
    trees = [t for t in spec.get("trees") or [] if isinstance(t, dict) and "age" in t and not t.get("lineup")]
    kinds: dict[str, list[float]] = {}
    for tree in trees:
        kinds.setdefault(str(tree.get("species")), []).append(float(tree["age"]))
    for kind, ages in kinds.items():
        if len(ages) >= STAND and max(ages) - min(ages) <= ONE_AGE * max(ages):
            years = f"{min(ages):.0f} to {max(ages):.0f}" if max(ages) - min(ages) >= 1 else f"{max(ages):.0f}"
            out.append(f"trees: {len(ages)} {kind} of one age ({years} years) look planted: give the scatter "
                       f"an age_range from young to old, for example [{max(ages) * 0.25:.0f}, {max(ages) * 1.6:.0f}]")
    if len(trees) >= 6 and len(kinds) == 1:
        out.append(f"trees: all {len(trees)} are {next(iter(kinds))}: unless this is a pure stand, mix in one or two other species")
    return out


def _wood(spec: dict) -> list[str]:
    """A wood with the sky under its crowns, and one in mist that no sun gets into."""
    wood, out = spec.get("wood"), []
    if not isinstance(wood, dict):
        return out
    from .trees.wood import resolve
    here = resolve(wood)
    sky, land = spec.get("sky") or {}, spec.get("terrain") or {}
    height, bearing = float(sky.get("sun_elevation", 38.0)), float(sky.get("sun_azimuth", 135.0))
    flat = not land or land.get("preset") == "flat" and not any(float(land.get(k) or 0.0) > 0.0 for k in ("rim", "horizon_relief"))
    for camera in spec.get("cameras") or []:
        at, look = _stands_at(camera), camera.get("look_at")
        if at is None or not isinstance(look, (list, tuple)) or "location" not in camera:
            continue
        away = math.hypot(look[0] - camera["location"][0], look[1] - camera["location"][1])
        if len(look) > 2 and look[2] > away:
            continue                                     # it looks up
        if flat and here.reach < 60.0 * here.spacing:
            out.append(f"wood: camera {camera.get('name', '?')!r} looks along level ground: the sky shows as a bright slit under the far crowns; let the land rise behind "
                       "(terrain.rim 50) or the wood go on for 60 times its spacing (wood.reach)")
        if spec.get("air") is not None and 0.0 < height < 50.0 and _apart(at, bearing) > AHEAD and not here.sun_lanes and not here.glades:
            out.append(f"wood: camera {camera.get('name', '?')!r} looks toward the sun through mist, but nothing lets the sun in under a closed roof: sun_lanes 5 opens lanes "
                       "toward it; see with `geosky light` what gets through")
    return out


def _light(spec: dict) -> list[str]:
    out = []
    sky = spec.get("sky") or {}
    height, bearing = float(sky.get("sun_elevation", 38.0)), float(sky.get("sun_azimuth", 135.0))
    if height > 60.0:
        out.append(f"sky: the sun stands at {height:.0f} degrees: a high sun flattens everything; 15 to 40 gives shape")
    air = spec.get("air")
    for camera in spec.get("cameras") or []:
        at = _stands_at(camera)
        if at is None or height < 0.0:
            continue
        apart = _apart(at, bearing)
        if apart < BEHIND:
            out.append(f"camera {camera.get('name', '?')!r}: the sun stands behind the camera (within {apart:.0f} degrees): flat light, no shadows "
                       "to model the forms; put it to the side or three quarters behind the subject")
        elif apart > AHEAD and not air_part.even(air) and spec.get("terrain") is not None:
            out.append(f"camera {camera.get('name', '?')!r} looks toward the light: painted haze does not glow there; \"air\": \"haze\" does "
                       "(see Air), and sky.sun_disc shows the sun itself if it is in the frame")
    return out


def _sky(spec: dict) -> list[str]:
    sky = spec.get("sky") or {}
    if spec.get("clouds") or sky.get("overcast") or sky.get("dusk") or spec.get("wood") is not None:   # a roof of crowns hides the sky
        return []
    place = spec.get("environment")
    given = isinstance(place, dict) and any("high_clouds" in note for note in place.get("notes", ()))   # the environment's, not the author's
    if not float(sky.get("high_clouds", 0.0) or 0.0):
        return ["sky: empty: a bare sky is rare in a good photograph; put clouds in the distance, low in the frame "
                "({\"preset\": \"cumulus_field\"} some kilometers off), or high_clouds 0.2"]
    if given:
        return ["sky: only the thin high cloud that the environment brings: clouds in the distance, low in the frame, give it depth "
                "({\"preset\": \"cumulus_field\"} some kilometers off)"]
    return []


def _cameras(spec: dict) -> list[str]:
    out = []
    for camera in spec.get("cameras") or []:
        name = camera.get("name", "?")
        eye = camera.get("eye_height")
        if eye is not None and float(eye) > 2.5 and "elevation" not in camera and not camera.get("along"):
            out.append(f"camera {name!r}: {float(eye):.1f} m above the ground: a person holds a camera at 1.5 to 1.7 m, and a picture from "
                       "higher reads as a survey unless it is plainly taken from a hill or a tower")
        if float(camera.get("lens", 50.0)) > 135.0:
            out.append(f"camera {name!r}: a {float(camera['lens']):.0f} mm lens from far away flattens the scene into a backdrop; 27 to 50 mm "
                       "from nearer gives depth")
    return out


def _picture(spec: dict) -> list[str]:
    out = []
    if spec.get("look") is False and not (spec.get("render") or {}).get("transparent"):
        out.append("look: the picture is not developed: without lens and film it looks computed however good the scene is")
    grass = spec.get("grass")
    if isinstance(grass, dict) and grass.get("field_patches") == 0:
        out.append("grass: field_patches 0 is one even carpet to the horizon; even a lawn has a little (0.1)")
    return out


def advise(spec: dict) -> list[str]:
    """Plain lines about what this spec is likely to give away, most telling first. Takes a normalized spec."""
    return _trees(spec) + _wood(spec) + _light(spec) + _sky(spec) + _cameras(spec) + _picture(spec)
