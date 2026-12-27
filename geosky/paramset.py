"""Documented parameter sets.

Every element of geosky (a tree, a cloud, a patch of grass) takes its settings as a dataclass
whose fields carry a meaning and a range. That table is what a person or an AI agent reads to
decide what to change, so write each ``doc`` as plain advice: what the number does to the
picture and which way to move it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


def P(default, lo=None, hi=None, doc: str = "", group: str = "general", choices=None):
    """Declare one parameter: default, allowed range or choices, meaning, and group."""
    kw = {"default_factory": (lambda: list(default))} if isinstance(default, (list, tuple)) else {"default": default}
    return field(metadata={"lo": lo, "hi": hi, "doc": doc, "group": group, "choices": choices}, **kw)


@dataclass
class ParamSet:
    """Base class: adds describe(), to_dict(), from_dict() and validate() to a dataclass."""

    def describe(self) -> list[dict]:
        """One entry per parameter: name, value, range, group and meaning."""
        out = []
        for f in fields(self):
            m = f.metadata
            out.append({"name": f.name, "value": getattr(self, f.name), "min": m.get("lo"), "max": m.get("hi"),
                        "choices": m.get("choices"), "group": m.get("group"), "doc": m.get("doc")})
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict, strict: bool = True):
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown and strict:
            raise ValueError(f"Unknown {cls.__name__} parameter(s): {sorted(unknown)}. Known: {sorted(names)}")
        obj = cls(**{k: v for k, v in values.items() if k in names})
        obj.notes = obj.validate()
        return obj

    def validate(self) -> list[str]:
        """Clamp numbers to their range and return a note for each change."""
        notes = []
        for f in fields(self):
            m = f.metadata
            v = getattr(self, f.name)
            if v is None or isinstance(v, (list, tuple, dict, bool)):
                continue
            if m.get("choices"):
                if v not in m["choices"]:
                    raise ValueError(f"{f.name}={v!r} is not one of {m['choices']}")
                continue
            lo, hi = m.get("lo"), m.get("hi")
            if isinstance(v, str):
                continue
            if lo is not None and v < lo:
                setattr(self, f.name, type(v)(lo))
                notes.append(f"{f.name} raised from {v} to its minimum {lo}")
            if hi is not None and v > hi:
                setattr(self, f.name, type(v)(hi))
                notes.append(f"{f.name} lowered from {v} to its maximum {hi}")
        return notes
