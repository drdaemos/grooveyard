"""Spotify access through SpotAPI (unofficial web-player client) and public embed pages.

All functions are synchronous; each runs its own event loop, so call them from worker threads.
Login is the owner's sp_dc cookie, needed for private playlists and playlist writes.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from contextlib import aclosing, asynccontextmanager
from typing import Any

import requests

from . import config, db

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
_http = requests.Session()
_http.headers["User-Agent"] = UA
_NEXT = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)
_ID = re.compile(r"(?:spotify:|open\.spotify\.com/(?:intl-\w+/)?)(track|playlist)[:/]([A-Za-z0-9]{22})")
DAY = 86400
log = logging.getLogger(__name__)


class SpotifyError(RuntimeError):
    pass


def parse(value: str, kind: str) -> str:
    """Accept a URL, URI or bare id; return 'spotify:<kind>:<id>'."""
    value = value.strip()
    m = _ID.search(value)
    if m:
        if m.group(1) != kind:
            raise ValueError(f"expected a {kind} link, got a {m.group(1)}")
        return f"spotify:{kind}:{m.group(2)}"
    if re.fullmatch(r"[A-Za-z0-9]{22}", value):
        return f"spotify:{kind}:{value}"
    raise ValueError(f"not a Spotify {kind}: {value}")


def _id(uri: str) -> str:
    return uri.rsplit(":", 1)[-1]


def cookie() -> str | None:
    raw = config.get_secret("SPOTIFY_COOKIE")
    if not raw:
        return None
    return raw if "=" in raw else f"sp_dc={raw}"


def _run(coro):
    return asyncio.run(coro)


@asynccontextmanager
async def _private():
    from spotapi import Private

    c = cookie()
    if not c:
        raise SpotifyError("Spotify login needed: add your sp_dc cookie in Settings")
    async with Private.from_cookies(c) as p:
        yield p


def _track_dict(t: Any) -> dict:
    """Normalise a SpotAPI track-like model."""
    from spotapi import to_dict

    d = to_dict(t)
    artists = d.get("artists") or {}
    items = artists.get("items") if isinstance(artists, dict) else artists
    names = [((a.get("profile") or {}).get("name") or a.get("name") or "") for a in (items or [])]
    if not names and d.get("first_artist"):
        fa = d["first_artist"]
        names = [((fa.get("profile") or {}).get("name") or "")]
    album = d.get("album_of_track") or {}
    covers = ((album.get("cover_art") or {}).get("sources")) or []
    dur = d.get("track_duration") or d.get("duration") or {}
    attrs = d.get("playlist_audio_attributes") or {}
    key = attrs.get("key") or {}
    return {
        "spotify_uri": d.get("uri"),
        "title": d.get("name") or "",
        "artist": ", ".join(n for n in names if n),
        "album": album.get("name"),
        "duration_ms": (dur.get("total_milliseconds") if isinstance(dur, dict) else dur) or None,
        "image_url": min(covers, key=lambda c: abs((c.get("width") or 0) - 300))["url"] if covers else None,
        "bpm": round(attrs["bpm"], 2) if attrs.get("bpm") else None,
        "key": (key.get("camelot_key") or {}).get("value"),
    }


# ---------- reads ----------
def playlist_tracks(uri: str) -> list[dict]:
    """Tracks of a playlist, with Spotify's BPM and key where it provides them."""
    from spotapi import Catalogue, Public

    async def public():
        out = []
        async with aclosing(Public.get_playlist_tracks(uri, limit=100)) as pages:
            async for page in pages:
                out += [_track_dict(t) for t in page]
        return out

    async def private():
        out = []
        async with _private() as p, Catalogue(p.session) as cat:
            async with aclosing(cat.get_playlist_tracks(uri, limit=100)) as pages:
                async for page in pages:
                    out += [_track_dict(t) for t in page]
        return out

    try:
        tracks = _run(public())
    except Exception as e:  # noqa: BLE001  private playlist or anonymous access refused
        if not cookie():
            raise SpotifyError(f"Could not read playlist anonymously ({e}); log in to read private playlists") from e
        tracks = _run(private())
    return [t for t in tracks if t["spotify_uri"] and t["spotify_uri"].startswith("spotify:track:")]


def playlist_name(uri: str) -> str:
    from spotapi import Public

    try:
        return _run(Public.get_playlist(uri)).name
    except Exception:  # noqa: BLE001
        embed = _embed_entity("playlist", _id(uri))
        return (embed or {}).get("name") or "Untitled crate"


def playlist_recommendations(uri: str, limit: int = 100) -> list[dict]:
    from spotapi import Public

    key = f"spotify:recs:{uri}:{limit}"
    cached = db.cache_get(key, DAY)
    if cached is not None:
        return cached
    out = [_track_dict(t) for t in _run(Public.get_playlist_recommendations(uri, limit=limit))]
    db.cache_put(key, out)
    return out


def radio(track_uri: str) -> list[dict]:
    """Spotify's radio playlist for a track (about 50 tracks)."""
    from spotapi import Public

    key = f"spotify:radio:{track_uri}"
    cached = db.cache_get(key, 7 * DAY)
    if cached is not None:
        return cached
    res = _run(Public.get_radio(track_uri))
    out = [t for t in playlist_tracks(res.uri) if t["spotify_uri"] != track_uri] if res else []
    previews = playlist_previews(res.uri) if res else {}
    for t in out:
        t["preview_url"] = previews.get(t["spotify_uri"])
    db.cache_put(key, out)
    return out


def search(artist: str, title: str) -> list[dict]:
    from spotapi import Public

    q = f"{artist} {title}".strip()
    key = f"spotify:search:{q.lower()}"
    cached = db.cache_get(key, 30 * DAY)
    if cached is not None:
        return cached

    async def go():
        async with aclosing(Public.search_tracks(q, limit=10)) as pages:
            async for page in pages:
                return [_track_dict(t) for t in page]
        return []

    out = _run(go())
    db.cache_put(key, out)
    return out


def _embed_entity(kind: str, sid: str) -> dict | None:
    r = _http.get(f"https://open.spotify.com/embed/{kind}/{sid}", timeout=20)
    if r.status_code != 200:
        return None
    m = _NEXT.search(r.text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))["props"]["pageProps"]["state"]["data"]["entity"]
    except (KeyError, json.JSONDecodeError):
        return None


def track_preview(track_uri: str) -> str | None:
    key = f"spotify:preview:{track_uri}"
    cached = db.cache_get(key, 30 * DAY)
    if cached or db.cache_get(key, DAY) is not None:  # "no preview" is asked again after a day
        return cached or None
    e = _embed_entity("track", _id(track_uri))
    if e is None:  # the page did not load; that says nothing about the preview
        return None
    url = (e.get("audioPreview") or {}).get("url") or ""
    db.cache_put(key, url)
    return url or None


def playlist_previews(uri: str) -> dict[str, str]:
    """Preview URLs for up to 100 playlist tracks in one request."""
    e = _embed_entity("playlist", _id(uri)) or {}
    return {
        t["uri"]: t["audioPreview"]["url"]
        for t in e.get("trackList") or []
        if t.get("uri") and (t.get("audioPreview") or {}).get("url")
    }


# ---------- account ----------
def my_playlists() -> list[dict]:
    """The owner's playlists, including those inside folders. `folder` is the folder path.

    Folders on one level are fetched at once; the listing keeps Spotify's own order.
    """
    async def items(p, folder_uri: str | None) -> list:
        out = []
        async with aclosing(p.library.pages(limit=100, folder=folder_uri)) as pages:
            async for page in pages:
                out.extend(page.items)
        return out

    async def walk(p, folder_uri: str | None, path: list[str]) -> list[dict]:
        level = await items(p, folder_uri)
        subfolders = [i for i in level if ":folder:" in (i.uri or "")]
        nested = dict(zip((i.uri for i in subfolders), await asyncio.gather(*(walk(p, i.uri, path + [i.name]) for i in subfolders))))
        out: list[dict] = []
        for item in level:
            uri = item.uri or ""
            if uri in nested:
                out.extend(nested[uri])
            elif (item.kind or "").lower() == "playlist" or uri.startswith("spotify:playlist:"):
                out.append({"uri": uri, "name": item.name, "folder": " › ".join(path)})
        return out

    async def go():
        async with _private() as p:
            return await walk(p, None, [])

    return _run(go())


PLAYLISTS_FRESH = 300  # seconds; older cached listings are served at once and refreshed behind
_refreshing = threading.Lock()


def _playlists_key() -> str:
    # One cache per Spotify login, so switching accounts never shows the old account's playlists.
    return "spotify:playlists:" + hashlib.sha256((cookie() or "").encode()).hexdigest()[:16]


def refresh_playlists() -> list[dict]:
    out = my_playlists()
    db.cache_put(_playlists_key(), out)
    return out


def _refresh_behind() -> None:
    if not _refreshing.acquire(blocking=False):
        return  # a refresh is already running

    def run():
        try:
            refresh_playlists()
        except Exception:  # noqa: BLE001 - the cached listing stays; the next open retries
            log.warning("Spotify playlist refresh failed", exc_info=True)
        finally:
            _refreshing.release()

    threading.Thread(target=run, daemon=True, name="spotify-playlists").start()


def playlists(refresh: bool = False) -> list[dict]:
    """The owner's playlists, from cache when possible. A stale cache is returned at once and
    refreshed in the background, so the next listing is current."""
    if refresh:
        return refresh_playlists()
    key = _playlists_key()
    cached = db.cache_get(key, 365 * DAY)
    if cached is None:
        return refresh_playlists()
    if db.cache_get(key, PLAYLISTS_FRESH) is None:
        _refresh_behind()
    return cached


def warm_playlists() -> None:
    """Fill the playlist cache in the background, if logged in."""
    if cookie():
        _refresh_behind()


def verify_login() -> dict:
    async def go():
        async with _private() as p:
            profile = await p.get_profile()
            return {"ok": True, "name": getattr(profile, "name", None) or getattr(profile, "username", None)}

    try:
        return _run(go())
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


def create_playlist(name: str) -> str:
    """Make an empty playlist in the owner's library; return its URI."""
    from spotapi.playlist import PlaylistHandler

    async def go():
        async with _private() as p:
            return (await PlaylistHandler(p.session).create_playlist(name)).playlist_id

    uri = _run(go())
    db.cache_drop(_playlists_key())
    return uri


def add_to_playlist(playlist_uri: str, track_uris: list[str]) -> None:
    from spotapi import Playlist

    async def go():
        async with _private() as p:
            await Playlist(p.session, _id(playlist_uri)).add_tracks(*track_uris)

    _run(go())


def remove_from_playlist(playlist_uri: str, track_uris: list[str]) -> None:
    """Remove every occurrence of the tracks, so that a repeated one does not come back on sync."""
    from spotapi import Playlist

    async def go():
        async with _private() as p:
            playlist = Playlist(p.session, _id(playlist_uri))
            entries = [e async for e in playlist.items() if e.uri in set(track_uris)]
            await playlist.remove_occurrences(*entries)

    _run(go())
