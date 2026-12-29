import os

import pytest


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GROOVEYARD_DATA", str(tmp_path))
    monkeypatch.setenv("GROOVEYARD_NO_KEYRING", "1")
    monkeypatch.setenv("GROOVEYARD_ENV_FILE", str(tmp_path / "none.env"))
    for name in ("SPOTIFY_COOKIE", "COSINE_CLUB_API_KEY", "LASTFM_API_KEY", "SOULSEEK_USERNAME", "SOULSEEK_PASSWORD", "YOUTUBE_COOKIES"):
        monkeypatch.delenv(name, raising=False)
    from grooveyard import structure

    monkeypatch.setattr(structure, "available", lambda: False)  # no model downloads in tests
    yield tmp_path
    from grooveyard import db

    for conn in getattr(db._local, "conns", {}).values():
        conn.close()
    db._local.conns = {}
    os.environ.pop("GROOVEYARD_DATA", None)
