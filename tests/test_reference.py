"""The page of all parameters."""
import types

import pytest

from geosky import cli


def test_the_page_survives_when_blender_is_missing(tmp_path, monkeypatch):
    page = tmp_path / "docs" / "reference.md"
    page.parent.mkdir()
    page.write_text("all of it")

    def missing():
        raise SystemExit("no Blender")
    monkeypatch.setattr(cli, "_catalog", missing)
    with pytest.raises(SystemExit):
        cli.cmd_reference(types.SimpleNamespace(out=str(page)))
    assert page.read_text() == "all of it"
