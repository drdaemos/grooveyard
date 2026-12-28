"""The Spotify playlist listing is served from cache and refreshed behind the owner's back."""
import time

from grooveyard import db, spotify


def _fake_spotify(monkeypatch, cookie="sp_dc=one"):
    calls = []
    monkeypatch.setenv("SPOTIFY_COOKIE", cookie)

    def fetch():
        calls.append(time.time())
        return [{"uri": f"spotify:playlist:{len(calls)}", "name": f"List {len(calls)}", "folder": ""}]

    monkeypatch.setattr(spotify, "my_playlists", fetch)
    return calls


def _wait_for_refresh():
    with spotify._refreshing:  # held while a background refresh runs
        pass


def test_first_listing_fetches_then_cache_answers(monkeypatch):
    calls = _fake_spotify(monkeypatch)
    first = spotify.playlists()
    assert spotify.playlists() == first
    assert len(calls) == 1


def test_stale_listing_is_returned_at_once_and_refreshed_behind(monkeypatch):
    calls = _fake_spotify(monkeypatch)
    first = spotify.playlists()
    db.connect().execute("UPDATE cache SET fetched_at = fetched_at - ?", (spotify.PLAYLISTS_FRESH + 1,))
    assert spotify.playlists() == first  # no waiting on Spotify
    _wait_for_refresh()
    assert len(calls) == 2
    assert spotify.playlists()[0]["name"] == "List 2"


def test_refresh_reloads_and_each_login_has_its_own_cache(monkeypatch):
    calls = _fake_spotify(monkeypatch)
    spotify.playlists()
    assert spotify.playlists(refresh=True)[0]["name"] == "List 2"
    monkeypatch.setenv("SPOTIFY_COOKIE", "sp_dc=two")
    assert spotify.playlists()[0]["name"] == "List 3"
    assert len(calls) == 3
