"""Species presets: growth parameters plus the bark and foliage that go with them."""

from __future__ import annotations

SPECIES: dict[str, dict] = {
    "generic": {
        "description": "A plain broadleaf tree with a short trunk and a rounded crown.",
        "params": {"side_vigor": 0.6, "side_vigor_mature": 1.0, "maturity_age": 20},
        "bark": "oak",
        "foliage": "oak",
    },
}
