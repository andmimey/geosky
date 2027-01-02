"""Where the cloud files of an unsaved scene go. Needs no Blender."""

import os
import tempfile

import pytest

from geosky.sky import clouds


def test_the_temp_folder_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("GEOSKY_CACHE", raising=False)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    assert clouds.shared_folder() == os.path.join(str(tmp_path), "geosky_cache")


def test_a_named_folder_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("GEOSKY_CACHE", str(tmp_path / "mine"))
    assert clouds.shared_folder() == os.path.join(str(tmp_path / "mine"), "clouds")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a user who can be refused")
def test_a_folder_of_ones_own_when_another_user_made_the_shared_one(tmp_path, monkeypatch):
    monkeypatch.delenv("GEOSKY_CACHE", raising=False)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    taken = tmp_path / "geosky_cache"
    taken.mkdir()
    taken.chmod(0o555)
    try:
        folder = clouds.shared_folder()
        assert folder != str(taken) and folder.startswith(str(taken) + "_")
    finally:
        taken.chmod(0o755)
