"""Faces over time: blinks, gaze, breath, small movements at rest, a smile, a laugh. NumPy only.

    play = motion.Motion(8.0, [("look", 1.8, {"to": [-9, -2], "hold": 0.9}), ("smile", 3.2), ("laugh", 4.2)], motion.MotionParams(seed=3))
    now = play(2.5)                                   # the moment 2.5 seconds in: now.values, now.gaze, now.body
    someone.show(now.values, gaze=now.gaze, body=now.body)               # person.Person, in Blender
    vertices = motion.Carrier(model, identity, rotations, figure).at(now.body)(face(now.values, gaze=now.gaze))      # or without

Nothing is stored and nothing depends on the step before: any time can be asked for, in any order, and gives the same face for the
same seed. What someone does on purpose is a list of acts, each a name, a time in seconds and settings:

- ``smile``: ``strength`` 0.55, ``hold`` 1.2 seconds, ``linger`` 1.4 seconds of slow fading after it;
- ``laugh``: ``strength`` 0.8, ``bursts`` 6, ``again`` 2 (bursts of a second, weaker bout after a breath; 0 for none), ``linger``;
- ``amused``: a breath through the nose with a closed smile, ``strength`` 0.5;
- ``look``: ``to`` degrees to the person's left and up from where the eyes rest, ``hold`` seconds, None to stay there;
- ``question``, ``emphasis``, ``thought``: lift the brows, give a word weight, or knit the brows briefly. Each takes ``strength`` 1;
- ``blink``: ``depth`` 1.

All else comes by itself from ``MotionParams``: blinks, breath, drift of the head, small jumps of the eyes.

Where the timing comes from. Each part of a face has its own; one curve for all of it is what looks like a robot.

- Blink: the lid comes down in 75 to 100 ms (Evinger et al. 1991; 50 to 130 in Stern et al. 1984), is shut for 10 to 50 ms (Ousler et al.
  2014) and opens more slowly, all as reviewed in https://doi.org/10.3389/fnsys.2023.1242654. The opening slows down toward its end, which is
  taken at 95 %; viewers found 9 pictures at 30 a second (300 ms) the most natural length, liked lids that shut fully, and did not notice
  whether the lower lid moves (Trutoiu et al. 2011, "Modeling and Animating Eye Blinks", ACM Trans. Appl. Perception). 17 blinks a minute at
  rest (Bentivoglio et al. 1997, https://pubmed.ncbi.nlm.nih.gov/9399231/). 97 % of gaze shifts over 33 degrees come with a blink that starts
  together with them (Evinger et al. 1994, "Not looking while leaping"), smaller ones less often.
- Smile: 0.5 to 0.7 s to rise (0.52, spread 0.31, alone; 0.67, spread 0.24, in company), and 0.67 s for the main part of the fall when the
  eyes take part (Schmidt et al. 2003, https://sites.pitt.edu/~kschmidt/schmidtetal03.pdf). Left and right differ by little and to neither side
  (Schmidt et al. 2006, https://sites.pitt.edu/~kschmidt/schmidt06DS.pdf).
- Laugh: pushes of breath 4.6 times a second (spread 1.1), fits of 3.7 s (spread 2.2) that empty the lungs by 1.55 liters, three quiet breaths
  (Filippelli et al. 2001, https://doi.org/10.1152/jappl.2001.90.4.1441). The trunk leans at 0.5 to 1.5 Hz and the shoulders shake at 3.5 to 6
  (Niewiadomski et al. 2014, https://doi.org/10.1145/2663204.2663240). The face starts with the first sound and is back at rest 1.2 s (spread
  0.5) after the last, often with a blink (Ishi et al. 2019, https://doi.org/10.1017/ATSIP.2018.32).

Set by eye, without a source: how far head, chest and shoulders go, the order in which cheeks and lids join a smile (0.05 to 0.15 s after the
corners of the mouth), the length of a jump of the eyes (21 ms and 2.2 ms a degree, a rule of thumb) and how long they rest.

Not done: speech, sound, pupils, and the slight turn of the lower lid to the nose in a blink.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import expression as faces
from .surface import MM, step

#: Blinks: seconds to close, shut, and to open, each lowest, middle, highest.
CLOSE, SHUT, OPEN = (0.070, 0.085, 0.110), (0.004, 0.012, 0.025), (0.150, 0.195, 0.270)
#: From this value of the control ``blink`` on, the lids of ``expression.py`` look shut; the rest is how firmly they meet.
LOOKS_SHUT = 0.80
#: Pushes of breath a second in a laugh.
BURSTS = 4.6
#: Most degrees the eyes turn from where they rest. The head has to do more.
EYES_TURN = 18.0
#: Whole faces an act goes to at full strength, on top of the face at rest. Closed lips: ``SMILE``; what a laugh adds: ``LAUGH``.
SMILE = {"smile": 1.0, "cheek_raise": 0.95, "squint": 0.44, "wide_eyes": 0.12, "dimple": 0.12}
#: ``wide_eyes`` takes back what ``squint`` does to the upper lid: glad eyes are narrow from below, and from above they look drunk.
LAUGH = {"smile": 0.95, "cheek_raise": 1.0, "squint": 0.62, "wide_eyes": 0.34, "upper_lip_up": 0.74, "jaw_open": 0.50, "nose_wrinkle": 0.05}


@dataclass
class MotionParams(ParamSet):
    blink_rate: float = P(17.0, 0.0, 60.0, "Blinks a minute that come by themselves. 17 at rest, 26 in talk, 5 when reading.", "eyes")
    blink_partial: float = P(0.15, 0.0, 1.0, "Share of the blinks that do not close the eye all the way.", "eyes")
    wander: float = P(1.0, 0.0, 3.0, "Size of the small jumps the eyes make all the time: 1 goes from one eye to the other of someone 1.6 m away. 0 stares.", "eyes")
    glances: float = P(0.0, 0.0, 30.0, "Looks to the side a minute that come by themselves, a second or so each.", "eyes")
    breath: float = P(1.0, 0.0, 3.0, "Depth of the breath. 2 is seen from across a room.", "body")
    breath_rate: float = P(14.0, 6.0, 40.0, "Breaths a minute.", "body")
    drift: float = P(1.0, 0.0, 3.0, "How far the head moves slowly without a reason. 1 is about a degree; 0 is a statue.", "body")
    fidget: float = P(1.0, 0.0, 3.0, "Tiny uneven changes around the mouth and lids.", "face")
    uneven: float = P(1.0, 0.0, 3.0, "How much the left and the right half of the face differ in strength and timing. 0 is a mirror.", "face")
    fps: float = P(0.0, 0.0, 240.0, "Pictures a second of the film, so that every full blink has one picture with the eye shut; 0 leaves blinks where they fall.", "eyes")
    seed: int = P(0, 0, None, "Another run of the same settings.")
    brows: float = P(1.0, 0.0, 3.0, "How lively the brows are. 0 leaves them to the resting face and the pull of the eyes.", "face")


@dataclass
class Moment:
    """What to do at one time. ``values`` are controls of ``expression.py``; ``gaze`` degrees to the person's left and up from where the
    eyes rest; ``body``: ``yaw`` (left), ``pitch`` (up), ``roll`` (to the left shoulder) of the head and ``lean`` (forward) of the chest in degrees,
    ``shoulders`` up in millimeters, ``breath`` as the fill of the chest: 0 after a quiet breath out, 1 after one in. The swing tuple carries the recent turns for the hair."""

    values: dict
    gaze: tuple
    body: dict


# ---------------------------------------------------------------- shapes in time
def ease(u):
    """0 to 1 as a hand or a lid goes from one place to another: at rest at both ends, fastest in the middle (the least jerk)."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def lid(t, start, close, shut, open_):
    """One blink as values of the control, 0 open to 1 shut: down fast, up more slowly and slower toward the end."""
    u = np.clip((t - start - close - shut) / open_, 0, 1)
    tail = np.clip((t - start - close - shut) / (2.4 * open_), 0, 1)
    late = lambda x: ease(1 - (1 - x) ** 1.6)
    way = ease((t - start) / close) * (1 - 0.92 * late(u) - 0.08 * late(tail))
    return LOOKS_SHUT * way + (1 - LOOKS_SHUT) * way ** 12            # else an eye looks shut for twice as long as it is


def swell(t, start, rise, hold, fall, linger):
    """A smile: up in ``rise``, and after ``hold`` most of the way down in ``fall`` and the rest over ``linger`` more."""
    after = t - start - rise - hold
    return ease((t - start) / rise) * (1 - 0.55 * ease(after / fall) - 0.45 * ease(after / (fall + linger)))


def push(t, start, length):
    """One burst of a laugh, 0 to 1 and back: up in a third of ``length``."""
    u = (t - start) / length
    return np.where(u < 0.35, ease(u / 0.35), 1 - ease((u - 0.35) / 0.65))


class _Noise:
    """A smooth curve without a period, about -1 to 1: seven waves between two frequencies (Hz)."""

    def __init__(self, rng, low, high):
        self.f = np.exp(rng.uniform(np.log(low), np.log(high), 7))
        self.a = rng.uniform(0.5, 1.0, 7) / np.sqrt(self.f / low)
        self.a /= 1.6 * np.sqrt((self.a ** 2).sum() / 2)
        self.p = rng.uniform(0, 2 * np.pi, 7)

    def __call__(self, t):
        return np.tanh((self.a * np.sin(2 * np.pi * self.f * np.asarray(t, float)[..., None] + self.p)).sum(-1))


def _between(rng, low, middle, high):
    """A number near ``middle`` and never outside ``low`` and ``high``."""
    return float(rng.triangular(low, middle, high))


# ---------------------------------------------------------------- the play
ACTS = {"smile": {"strength": 0.55, "hold": 1.2, "linger": 1.4}, "laugh": {"strength": 0.8, "bursts": 6, "again": 2, "linger": 1.5},
        "amused": {"strength": 0.5, "linger": 1.2}, "look": {"to": (-10.0, 0.0), "hold": 1.0}, "blink": {"depth": 1.0},
        "question": {"strength": 1.}, "emphasis": {"strength": 1.}, "thought": {"strength": 1.}}


class Motion:
    """``seconds`` of one face. ``acts`` as in the head of this file; ``rest`` is the face between them, a name or a dict of controls."""

    def __init__(self, seconds: float, acts=(), params: MotionParams | dict | None = None, rest="relaxed"):
        self.params = p = MotionParams.from_dict(params) if isinstance(params, dict) else params or MotionParams()
        self.seconds = float(seconds)
        order = faces.names()
        self.rest = dict(zip(order, faces.settle_values(rest)))
        rng = lambda k: np.random.default_rng([p.seed, 7919, k])                # one for each part, so that a change here does not stir the rest
        self.acts = []
        for name, at, *more in acts:
            if name not in ACTS:
                raise ValueError(f"no act {name!r}; there are {', '.join(ACTS)}")
            given = dict(more[0]) if more else {}
            if set(given) - set(ACTS[name]):
                raise ValueError(f"{name} has no {', '.join(sorted(set(given) - set(ACTS[name])))}; it has {', '.join(ACTS[name])}")
            self.acts.append((name, float(at), {**ACTS[name], **given}))
        self.acts.sort(key=lambda a: a[1])
        self.noise = {k: _Noise(rng(100 + i), *band) for i, (k, band) in enumerate({
            "yaw": (0.05, 0.35), "pitch": (0.05, 0.35), "roll": (0.04, 0.25), "lean": (0.04, 0.2), "mouth": (0.08, 0.5), "mouth_left": (0.1, 0.6),
            "mouth_right": (0.1, 0.6), "brow": (0.06, 0.4), "lids": (0.1, 0.8), "breath": (0.03, 0.12), "swing": (0.3, 0.9)}.items())}
        self._mirth(rng(1))
        self._looks(rng(2))
        self._blinks(rng(3))
        self.phase = float(rng(4).uniform())
        self._brows(rng(5))

    # ---- what is drawn once
    def _mirth(self, rng):
        """Smiles and laughs, each as a set of times. Left and right get their own share and delay."""
        much = self.params.uneven
        self.smiles, self.laughs = [], []
        for name, at, a in self.acts:
            if name not in ("smile", "laugh", "amused"):
                continue
            tilt, late = 0.06 * much * rng.choice([-1, 1]) * rng.uniform(0.5, 1), 0.018 * much * rng.uniform(-1, 1)
            one = {"kind": name, "at": at, "strength": float(np.clip(a["strength"], 0, 1)), "tilt": tilt, "late": late, "linger": a["linger"]}
            if name == "smile":
                one.update(rise=_between(rng, 0.50, 0.65, 0.80), hold=a["hold"], fall=_between(rng, 0.6, 0.8, 1.1))
            else:
                bouts, start = [], at + (0.08 if name == "laugh" else 0.12)
                for count, force in ((int(a.get("bursts", 1)), 1.0), (int(a.get("again", 0)), 0.42)):
                    times = []
                    for k in range(count):                               # they come a little slower and weaker toward the end
                        length = (1 + 0.035 * k) * _between(rng, 0.92, 1, 1.08) / BURSTS * (1.0 if name == "laugh" else 1.5)
                        times.append((start, length, force * np.exp(-k / max(0.75 * count, 1)) * _between(rng, 0.85, 1, 1.1)))
                        start += length
                    if times:
                        bouts.append(times)
                    start += _between(rng, 0.50, 0.58, 0.68)             # the breath in before the next
                end = bouts[-1][-1][0] + bouts[-1][-1][1]
                first = bouts[0][-1][0] + bouts[0][-1][1]
                one.update(rise=_between(rng, 0.38, 0.45, 0.55) if name == "laugh" else 0.55, fall=_between(rng, 0.7, 0.9, 1.1), bouts=bouts, end=end, first=first,
                           turn=float(rng.choice([-1, 1]) * rng.uniform(0.6, 1.0)))
                one["hold"] = max(end - at - one["rise"] - 0.1, 0.1)
                self.laughs.append(one)
            self.smiles.append(one)

    def _brows(self, rng):
        """A lift leads a smile. In a laugh the eyes pull in once for the bout, then let go."""
        self.brows = []

        def gesture(at, rise, hold, fall, lift, knit=0.):
            side = self.params.uneven * rng.choice([-1, 1])
            self.brows.append((at, rise, hold, fall, lift, knit, side * rng.uniform(.05, .11), side * rng.uniform(.012, .032)))

        for one in self.smiles:
            at, s = one["at"], one["strength"]
            if one["kind"] == "laugh":
                gesture(at, .16, 0., .29, .54 * s)
                end = one["first"]
                gesture(at + .21, .31, max(0., end - at - .95), .56, 0., .24 * s)
                gesture(end - .21, .38, .03, .76, .37 * s)
            else:
                gesture(at, .19, .02, .62, (.74 if one["kind"] == "smile" else .32) * s)
        for at, _, up in self.targets:
            if up > 0:
                gesture(at, .18, .06, .48, .24 * min(up / 12, 1))
        for name, at, a in self.acts:
            if name in ("question", "emphasis", "thought"):
                s = np.clip(a["strength"], 0, 1)
                if name == "thought":
                    gesture(at, .34, .23, .51, 0., .26 * s)
                elif name == "question":
                    gesture(at, .23, .26, .48, .34 * s)
                else:
                    gesture(at, .16, .01, .33, .25 * s)

    def _looks(self, rng):
        """Where the eyes and the head are sent: rows of time, left, up, and degrees for the jump."""
        p, big = self.params, [(-1e3, 0.0, 0.0)]
        for name, at, a in self.acts:
            if name == "look":
                big.append((at, *map(float, a["to"])))
                if a["hold"] is not None:
                    big.append((at + a["hold"], 0.0, 0.0))
        t = 0.0
        while p.glances > 0:
            t += 1.0 + rng.exponential(max(60 / p.glances - 1.0, 0.1))
            if t > self.seconds:
                break
            hold = _between(rng, 0.5, 0.9, 1.8)
            if all(abs(t - at) > 2.5 for _, at, _ in self.acts):
                big += [(t, float(rng.choice([-1, 1]) * rng.uniform(5, 13)), float(rng.uniform(-6, 3))), (t + hold, 0.0, 0.0)]
        self.targets = sorted(big)
        # small jumps around that: between the eyes and the mouth of who is looked at
        self.jumps, t, last = [], -1.0, (0.0, 0.0)
        while t < self.seconds + 1:
            t += float(np.clip(rng.lognormal(np.log(0.65), 0.55), 0.22, 2.5))
            to = (float(rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) * p.wander), float(rng.normal(-0.2, 0.45) * p.wander))
            if any(-0.25 < t - at < 0.30 for at, *_ in self.targets):
                continue                                                 # a big one is on its way
            self.jumps.append((t, last, to))
            last = to

    def _blinks(self, rng):
        p, wanted = self.params, []                                      # start, depth
        for name, at, a in self.acts:
            if name == "blink":
                wanted.append((at, float(np.clip(a["depth"], 0, 1)), 2))
        for (t0, x0, y0), (t1, x1, y1) in zip(self.targets, self.targets[1:]):
            size = np.hypot(x1 - x0, y1 - y0)
            if p.blink_rate > 0 and rng.random() < 0.97 * min(1.0, 0.15 + size / 33):
                wanted.append((t1 - 0.01, 1.0, 1))
        for one in self.laughs:                                          # often as the face goes back
            if p.blink_rate > 0 and rng.random() < 0.6:
                wanted.append((one["at"] + one["rise"] + one["hold"] + rng.uniform(0.35, 0.8), 1.0, 1))
        t = -rng.uniform(0, 3)
        while p.blink_rate > 0 and t < self.seconds:
            mean = 60 / p.blink_rate
            t += float(np.clip(mean * rng.lognormal(-0.16, 0.6), 0.7, 3 * mean))
            if not any(one["at"] - 0.2 < t < one["end"] for one in self.laughs):
                wanted.append((t, float(rng.uniform(0.55, 0.85)) if rng.random() < p.blink_partial else 1.0, 0))
        self.blinks = []
        for at, depth, weight in sorted(wanted, key=lambda b: -b[2]):    # those asked for first; none too close to another
            if at > -1 and all(abs(at - b["start"]) > (0.45 if weight == 2 else 1.1) for b in self.blinks):
                close, shut, open_ = (_between(rng, *x) for x in (CLOSE, SHUT, OPEN))
                if depth < 1:
                    close, open_ = close * (0.6 + 0.4 * depth), max(open_ * (0.6 + 0.4 * depth), OPEN[0])
                start = at
                if p.fps > 0 and depth == 1:
                    middle = at + close + shut / 2
                    start += round(middle * p.fps) / p.fps - middle
                self.blinks.append({"start": start, "depth": depth, "times": (close, shut, open_), "other": 1 - 0.03 * p.uneven * rng.random(), "late": 0.004 * p.uneven * rng.uniform(-1, 1)})
        self.blinks.sort(key=lambda b: b["start"])

    # ---- the curves
    def _head_aim(self, t):
        """Where the head is sent by looks: a third of the way, later and more slowly than the eyes."""
        x, y = np.zeros_like(t), np.zeros_like(t)
        for (_, x0, y0), (at, x1, y1) in zip(self.targets, self.targets[1:]):
            go = ease((t - at - 0.05) / (0.38 + 0.012 * np.hypot(x1 - x0, y1 - y0)))
            x, y = x + 0.35 * (x1 - x0) * go, y + 0.25 * (y1 - y0) * go
        return x, y

    def _eye_aim(self, t):
        x, y = np.zeros_like(t), np.zeros_like(t)
        for (_, x0, y0), (at, x1, y1) in zip(self.targets, self.targets[1:]):
            go = ease((t - at) / (0.021 + 0.0022 * np.hypot(x1 - x0, y1 - y0)))
            x, y = x + (x1 - x0) * go, y + (y1 - y0) * go
        for at, (x0, y0), (x1, y1) in self.jumps:
            go = ease((t - at) / (0.021 + 0.0022 * np.hypot(x1 - x0, y1 - y0)))
            x, y = x + (x1 - x0) * go, y + (y1 - y0) * go
        return x, y

    def curves(self, t) -> dict:
        """Everything over the times ``t``: name -> array. Controls by their names; ``gaze_left``, ``gaze_up`` and the names of ``Moment.body``."""
        t, p, n = np.atleast_1d(np.asarray(t, float)), self.params, self.noise
        out = {k: np.full(len(t), float(v)) for k, v in self.rest.items()}
        toward = lambda name, goal, much: out.__setitem__(name, out[name] + (goal - out[name]) * np.clip(much, 0, 1) if goal > 0 else out[name])
        yaw, pitch = self._head_aim(t)
        roll, lean, shoulders = np.zeros((3, len(t)))
        # quiet breath: in for two fifths, out for the rest with a rest at its end
        phase = (t * p.breath_rate / 60 + self.phase + 0.10 * n["breath"](t)) % 1.0
        breath = np.where(phase < 0.4, ease(phase / 0.4), 1 - ease((phase - 0.4) / 0.48))
        breath = breath * (1 + 0.15 * n["breath"](0.7 * t + 9))
        glad = np.zeros(len(t))

        for one in self.smiles:
            s, laugh = one["strength"], one["kind"] == "laugh"
            env = lambda late=0.0, slow=1.0, linger=1.0: swell(t, one["at"] + late, one["rise"] * slow, one["hold"], one["fall"], one["linger"] * linger)
            alive = 1 + 0.06 * n["mouth"](1.7 * t)                       # never quite still while it lasts
            glad = np.maximum(glad, env())
            for side, sign in (("left", 1), ("right", -1)):
                toward("smile_" + side, SMILE["smile"] * min(1, 0.82 * s ** 0.8 * 1.1), env(max(0.0, sign * one["late"])) * alive * (1 + sign * one["tilt"]) / 1.12)
            toward("cheek_raise", SMILE["cheek_raise"] * s, env(0.06, 1.15) * alive / 1.06)
            toward("squint", SMILE["squint"] * s, env(0.13, 1.25, 0.6))          # the eyes join last and leave first
            toward("wide_eyes", SMILE["wide_eyes"] * s, env(0.13, 1.25, 0.6))
            toward("dimple", SMILE["dimple"] * s, env(0.10, 1.2))
            if one["kind"] == "smile":
                pitch, roll = pitch + 1.2 * s * env(0.1, 1.6), roll + 3.0 * s * np.sign(one["tilt"] or 1) * env(0.15, 2.0)
                continue

            # ---- a laugh, or one short breath through the nose
            beats, volume, last = np.zeros(len(t)), np.zeros(len(t)), None
            for bout in one["bouts"]:
                for start, length, force in bout:
                    beats = beats + force * push(t, start, 1.15 * length)
                    volume = volume - force * ease((t - start) / (0.8 * length))
                last = bout[-1][0] + bout[-1][1]
                empty = sum(f for *_, f in bout)
                volume = volume + empty * ease((t - last - 0.05) / 0.50)
            full = sum(f for _, _, f in one["bouts"][0])
            held = ease((t - one["at"]) / 0.25) * (1 - ease((t - one["end"] - 0.5) / 1.2))              # the quiet breath waits
            begun = ease((t - one["at"] - 0.02) / 0.42)
            fades = 1 - 0.55 * ease((t - one["first"] + 0.45) / 0.8)     # after the first bout the mouth stays less open
            going = begun * fades * (1 - ease((t - one["end"] + 0.25) / 0.75))
            eyes = begun * (1 - 0.25 * ease((t - one["first"] + 0.45) / 0.8)) * (1 - ease((t - one["end"] + 0.10) / 1.1))      # narrow for as long as the mouth is wide
            if laugh:
                breath = breath * (1 - held) + held * 0.4 + 2.2 * s * volume / full + 0.7 * s * ease((t - one["first"] - 0.05) / 0.45) * (1 - ease((t - one["first"] - 0.6) / 1.2))
                open_ = begun * (1 - ease((t - one["end"] + 0.15) / 0.65))
                toward("cheek_raise", LAUGH["cheek_raise"] * min(1, 1.15 * s), going)
                for side, sign in (("left", 1), ("right", -1)):
                    toward("smile_" + side, LAUGH["smile"], s * going * (1 + sign * one["tilt"]))
                toward("squint", LAUGH["squint"], s * eyes)
                toward("wide_eyes", LAUGH["wide_eyes"], s * eyes)
                toward("upper_lip_up", LAUGH["upper_lip_up"], s ** 0.7 * open_ * (0.75 + 0.25 * fades))
                # between two pushes the teeth nearly meet: a jaw that hangs there leaves a dark slot under the lip
                # The jaw starts opening before the first puff of breath. Keep the later beats quick.
                start, length, force = one["bouts"][0][0]
                peak = start + .60 * 1.15 * length
                rise = ease(1 + (t - peak) / .25)
                first = ease((peak - one["at"] - .02) / .42) * (.22 + .75 * force)
                jaw = s * open_ * (0.22 * fades + 0.75 * np.clip(beats, 0, 1))
                jaw += (s * first * rise - jaw) * (1 - ease((t - peak) / .06))
                toward("jaw_open", LAUGH["jaw_open"], jaw)
                toward("nose_wrinkle", LAUGH["nose_wrinkle"], s * going)
                # the head goes back with the first pushes, then sinks forward and comes up again
                back = ease((t - one["at"]) / 0.42) * (1 - ease((t - one["at"] - 0.50) / 0.75))
                sink = ease((t - one["at"] - 0.55) / 0.75) * (1 - ease((t - one["end"] - 0.05) / 1.1))
                pitch = pitch + s * (4.2 * back - 5.5 * sink - 1.3 * beats)
                roll = roll + s * one["turn"] * (3.4 * sink + 0.8 * back)
                yaw = yaw + s * one["turn"] * 2.4 * sink
                lean = lean + s * (-0.9 * back + 2.6 * sink + 0.35 * beats)
                shoulders = shoulders + s * (3.5 * going + 5.0 * beats)
            else:
                breath = breath * (1 - held) + held * 0.5 + 1.1 * s * volume / full
                toward("nose_wrinkle", 0.12, s * beats)
                toward("lip_press", 0.10, s * beats)
                pitch, lean, shoulders = pitch - 3.2 * s * push(t, one["bouts"][0][0][0], 1.0), lean + 0.8 * s * beats, shoulders + 3.0 * s * beats

        # at rest something always moves a little; less of it shows while the face is busy
        calm, f = 1 - 0.7 * glad, p.fidget
        both = n["mouth"](t)
        for side in ("left", "right"):
            out["smile_" + side] = out["smile_" + side] + f * calm * (0.030 * both + 0.025 * n["mouth_" + side](t))
        out["jaw_slack"] = out["jaw_slack"] + f * calm * 0.10 * np.maximum(n["mouth"](0.6 * t + 31), 0) * (1 - np.clip(out["jaw_open"] / 0.05, 0, 1))
        out["lip_press"] = out["lip_press"] + f * calm * 0.10 * step(n["mouth"](0.5 * t + 77), 0.45, 0.95)
        for at, rise, hold, fall, lift, knit, bias, delay in self.brows:
            # The inner ends share a pull. The stronger outer end starts first.
            for side, sign in (("left", 1), ("right", -1)):
                elapsed = t - at - max(0., -sign * delay)
                amount = p.brows * ease(elapsed / rise) * (1 - ease((elapsed - rise - hold) / fall))
                out["brow_inner_up"] += .38 * lift * amount
                out["brow_lower"] += .5 * knit * amount
                out["brow_outer_up_" + side] += (lift * (1 + sign * bias) + knit * (.09 + sign * bias)) * amount
        out["squint"] = out["squint"] + f * 0.030 * n["lids"](t)

        d = p.drift
        yaw = yaw + d * 1.4 * n["yaw"](t)
        pitch = pitch + d * 0.95 * n["pitch"](t) + 0.18 * p.breath * (breath - 0.5)
        roll = roll + d * 0.7 * n["roll"](t)
        lean = lean + d * 0.35 * n["lean"](t)

        # blinks close whatever the lids do
        for b in self.blinks:
            for side, share, late in (("blink_left", 1.0, 0.0), ("blink_right", b["other"], b["late"])):
                out[side] = np.maximum(out[side], b["depth"] * share * lid(t, b["start"] + late, *b["times"]))
        # the eyes stay on what they look at while the head moves
        x, y = self._eye_aim(t)
        soft = lambda a: EYES_TURN * np.tanh(a / EYES_TURN)
        out["gaze_left"], out["gaze_up"] = soft(x - yaw), soft(y - pitch + 0.0 * lean)
        for name in self.rest:
            out[name] = np.clip(out[name], -1.0 if name == "jaw_side" else 0.0, 1.0)
        return {**out, "yaw": yaw, "pitch": pitch, "roll": roll, "lean": lean, "shoulders": shoulders, "breath": p.breath * breath}

    def __call__(self, t: float) -> Moment:
        c = {k: float(v[0]) for k, v in self.curves(t).items()}
        body = {k: c[k] for k in BODY}
        # Sample backwards so a cut into the film has the same lead-in as a continuous take.
        ago = np.arange(193) / 96
        path = self.curves(np.maximum(t - ago, 0))
        angles = np.radians([path[k] for k in ("pitch", "roll", "yaw", "lean")])
        # Impulse response of a damped pendulum, for short and long locks. Subtract
        # today's position for inertia, keep the tilt relative to gravity separately.
        swing = []
        for rate in (17., 8.):
            w = np.sin(rate * ago) * np.exp(-.57 * rate * ago)
            lag = (angles - angles[:, :1]) @ (w / w.sum())
            swing.extend((*lag, *(angles[:2, 0] + lag[:2])))
        body["swing"] = tuple(swing)
        return Moment({k: c[k] for k in self.rest if c[k]}, (c["gaze_left"], c["gaze_up"]), body)


BODY = ("yaw", "pitch", "roll", "lean", "shoulders", "breath")


# ---------------------------------------------------------------- head, neck and chest of a posed body
class Carrier:
    """Small movements of a body that is posed already: a few degrees of head and chest, a breath. ``rotations`` are those the ``figure`` was
    made with. Every vertex goes with its joints; large movements want a new pose (``deform.Deformer``) instead.

        moved = Carrier(model, identity, rotations, figure).at({"pitch": 3, "breath": 1})
        moved(vertices)                               # the body: any face of ``figure``
        moved.head(points)                            # what is fixed to the head: hair, the small parts of the eyes
        moved.near(points, ties)                      # other things on the body, with ``ties = carrier.tie(points at rest)``"""

    JOINTS = ("spine_2", "spine_3", "neck", "head", "left_shoulder", "right_shoulder", "left_arm", "right_arm")

    def __init__(self, model, identity, rotations, figure):
        self.model, self.vertices = model, figure.vertices
        self.joints = np.asarray(model.shape(identity)[1], float)
        self.rotations = np.zeros((model.nj, 3)) if rotations is None else np.asarray(rotations, float)
        self.base = model.transforms(self.joints, self.rotations)[:2]
        posed = model.skin(model.shape(identity)[0], *self.base)
        self.off = np.median(self.vertices - posed, axis=0)                # the figure may have been set on the ground, on soles or a slope
        # the chest rises to the front and a little to the sides, most below the collarbones
        J, v, rest = model.J, self.vertices, figure.rest
        top, low = self.joints[J["neck"], 2], self.joints[J["spine_1"], 2]
        height = (rest[:, 2] - low) / (top - low)
        bones = {n: i for i, n in enumerate(model.rig_names)}
        trunk = np.where(np.isin(model.w_idx, [bones[n] for n in ("spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder")]), model.w_val, 0).sum(1)
        amount = trunk * step(height, 0.0, 0.55) * step(height, 1.06, 0.72)
        axis = self.joints[J["spine_3"], 1]
        front = step(axis - rest[:, 1], -0.02, 0.08)
        side = np.clip(rest[:, 0] / 0.14, -1, 1)
        self.chest = amount[:, None] * np.column_stack([1.2 * side * step(height, 0.8, 0.5), -3.0 * front, 1.0 * front]) * MM
        self.moves = np.isin(model.w_idx, np.flatnonzero([any(n.startswith(j) for j in ("spine_2", "spine_3", "neck", "head", "left", "right")) and not
                             any(x in n for x in ("leg", "knee", "foot", "toe")) for n in model.rig_names])) & (model.w_val > 0)
        self.moves = np.flatnonzero(self.moves.any(1))

    def tie(self, points):
        """For things on the body: the vertex each point goes with."""
        from .surface import Nearest
        return Nearest(self.vertices)(np.asarray(points, float))[1][:, 0]

    def at(self, body: dict | None):
        body = {k: float((body or {}).get(k, 0.0)) for k in BODY}
        return _Carried(self, body)


def _about(x=0.0, y=0.0, z=0.0):
    """A turn by degrees about the axes of the world, as a matrix for columns: x, then y, then z."""
    from .model import rodrigues
    a, b, c = rodrigues(np.radians([[x, 0, 0], [0, y, 0], [0, 0, z]]))
    return c @ b @ a


class _Carried:
    def __init__(self, carrier, body):
        self.carrier = c = carrier
        m = c.model
        # the body looks along -y: up is a turn about -x, forward about +x, to the left about +z, and toward the left shoulder about +y
        neck, head = 0.42, 0.58
        turns = {"spine_2": _about(x=0.5 * body["lean"]), "spine_3": _about(x=0.5 * body["lean"]),
                 "neck": _about(-neck * body["pitch"] - 0.5 * body["lean"], neck * body["roll"], neck * body["yaw"]),
                 "head": _about(-head * body["pitch"] - 0.5 * body["lean"], head * body["roll"], head * body["yaw"])}
        lift = np.degrees((body["shoulders"] + 2.0 * body["breath"]) * MM / abs(c.joints[m.J["left_arm"], 0] - c.joints[m.J["left_shoulder"], 0]))
        for side, sign in (("left", -1.0), ("right", 1.0)):
            turns[side + "_shoulder"], turns[side + "_arm"] = _about(y=sign * lift), _about(y=-sign * lift)          # the arm goes on hanging
        rotations = np.array(c.rotations)
        for name, turn in turns.items():
            j = m.J[name]
            whole = turn @ _matrix(m.orient[j] @ rotations[j])
            rotations[j] = m.orient[j].T @ _vector(whole)
        R, t = m.transforms(c.joints, rotations)[:2]
        R0, t0 = c.base
        self.turn = np.einsum("jmn,jkn->jmk", R, R0)                     # from the pose at rest to this one
        self.shift = t - np.einsum("jmn,jn->jm", self.turn, t0)
        self.swell = body["breath"]
        self._head = m.rig_names.index("head")

    def _apply(self, points, rows):
        m, p = self.carrier.model, points - self.carrier.off
        out = np.zeros_like(p)
        for k in range(m.w_idx.shape[1]):
            j, w = m.w_idx[rows, k], m.w_val[rows, k]
            on = np.flatnonzero(w > 0)
            out[on] += w[on, None] * (np.einsum("nij,nj->ni", self.turn[j[on]], p[on]) + self.shift[j[on]])
        return out / m.w_val[rows].sum(1, keepdims=True) + self.carrier.off + self.swell * self.carrier.chest[rows]

    def __call__(self, vertices):
        out = np.array(vertices, float)
        rows = self.carrier.moves
        out[rows] = self._apply(out[rows], rows)
        return out

    def head(self, points):
        p = np.asarray(points, float) - self.carrier.off
        return p @ self.turn[self._head].T + self.shift[self._head] + self.carrier.off

    def near(self, points, ties):
        return self._apply(np.asarray(points, float), ties)


def _matrix(v):
    from .model import rodrigues
    return rodrigues(np.asarray(v, float)[None])[0]


def _vector(R):
    """The axis-angle of a rotation matrix of less than half a turn."""
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * s if a < 1e-7 else a / (2 * np.sin(a)) * s
