import sys
import threading

import keyring
import pytest
from test_downloads import crate, finish, needs_ffmpeg, sources, tone  # noqa: F401

from grooveyard import config, db, downloads, youtube

COOKIES = "\n".join(f".youtube.com\tTRUE\t/\tTRUE\t0\t{n}\t{v}" for n, v in (("LOGIN_INFO", "a"), ("SAPISID", "b"), ("TOKEN", "old")))


@pytest.fixture
def vault(monkeypatch):
    """A keyring with the size limit of Windows Credential Manager."""
    kept = {}

    def put(app, name, value):
        assert len(value.encode("utf-16-le")) <= 2560
        kept[name] = value

    def drop(app, name):
        if kept.pop(name, None) is None:
            raise keyring.errors.PasswordDeleteError

    monkeypatch.setenv("GROOVEYARD_NO_KEYRING", "0")
    monkeypatch.setattr(keyring, "get_password", lambda app, name: kept.get(name))
    monkeypatch.setattr(keyring, "set_password", put)
    monkeypatch.setattr(keyring, "delete_password", drop)
    monkeypatch.setattr(youtube, "GAP_S", 0)
    return kept


@pytest.fixture
def ytdlp(monkeypatch, tmp_path):
    """Replace yt-dlp with a script. It gets the arguments, and `jar` as the cookie file."""
    def use(code):
        script = tmp_path / "fake_ytdlp.py"
        script.write_text("import sys, pathlib\nargs = sys.argv\njar = pathlib.Path(args[args.index('--cookies') + 1])\n" + code)
        monkeypatch.setattr(youtube, "_ytdlp_command_prefix", lambda: [sys.executable, str(script)])
    return use


def test_long_secrets_are_split_and_cleaned_up(vault):
    config.set_secret("YOUTUBE_COOKIES", "x" * 4500)
    assert config.get_secret("YOUTUBE_COOKIES") == "x" * 4500 and len(vault) == 6
    config.set_secret("YOUTUBE_COOKIES", "y" * 1500)
    assert config.get_secret("YOUTUBE_COOKIES") == "y" * 1500 and len(vault) == 3
    config.set_secret("YOUTUBE_COOKIES", None)
    assert config.get_secret("YOUTUBE_COOKIES") is None and vault == {}


def test_renewed_cookies_are_kept_and_the_file_is_removed(vault, ytdlp):
    config.set_secret(youtube.SECRET, COOKIES)
    ytdlp("assert 'TOKEN\\told' in jar.read_text()\njar.write_text(jar.read_text().replace('old', 'new'))\nprint('141')")
    assert youtube.verify_login() == {"ok": True}
    assert config.get_secret(youtube.SECRET) == COOKIES.replace("old", "new")
    assert list(config.cache_dir("downloads").iterdir()) == []


def test_an_ended_session_keeps_the_stored_cookies_and_says_so(vault, ytdlp):
    config.set_secret(youtube.SECRET, COOKIES)
    ytdlp("jar.write_text('# empty')\nprint('WARNING: The provided YouTube account cookies are no longer valid.')\nsys.exit(1)")
    assert "expired" in youtube.verify_login()["error"]
    assert config.get_secret(youtube.SECRET) == COOKIES


def test_an_account_without_premium_is_told_apart(vault, ytdlp):
    config.set_secret(youtube.SECRET, COOKIES)
    ytdlp("print('ERROR: [youtube] x: Requested format is not available. Use --list-formats')\nsys.exit(1)")
    assert "does not offer 256 kbps to this account" in youtube.verify_login()["error"]
    with pytest.raises(youtube.YouTubeError, match="no 256 kbps"):
        youtube.audio("abcdefghijk", lambda f, m: None, threading.Event())


def test_without_a_sign_in_nothing_is_fetched(crate, monkeypatch):  # noqa: F811
    _, tid = crate
    monkeypatch.setattr(youtube, "audio", lambda *a: pytest.fail("must not download"))
    downloads.start([tid])
    assert "sign in with YouTube Premium" in finish(tid)["error"]


@needs_ffmpeg
def test_low_quality_from_youtube_is_not_saved(crate, tmp_path, monkeypatch):  # noqa: F811
    _, tid = crate
    sources(monkeypatch, YouTube=[tone(tmp_path / "x.m4a", 6, "128k")])
    downloads.start([tid])
    assert finish(tid)["error"] == "YouTube: no 256 kbps version offered"
    assert db.one("SELECT file_path FROM tracks WHERE id=?", (tid,))["file_path"] is None


@needs_ffmpeg
def test_a_130_kbps_file_can_be_replaced_by_256(crate, tmp_path, monkeypatch):  # noqa: F811
    _, tid = crate
    db.attach_file(tid, str(tone(tmp_path / "old.m4a", 6, "128k")), bitrate=129)
    sources(monkeypatch, YouTube=[tone(tmp_path / "new.m4a", 6, "256k")])
    downloads.start([tid])
    assert finish(tid)["status"] == "done"
    assert db.one("SELECT bitrate FROM tracks WHERE id=?", (tid,))["bitrate"] > 200
