"""Recommendation sources. Each one proposes candidate tracks for seed tracks and may fail on
its own without breaking the others."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import requests

from . import config, db, spotify
from .music import same_song

log = logging.getLogger(__name__)
DAY = 86400
_http = requests.Session()
_http.headers["User-Agent"] = "grooveyard/0.1"


@dataclass
class Candidate:
    artist: str
    title: str
    source: str
    spotify_uri: str | None = None
    youtube_id: str | None = None
    cosine_id: str | None = None
    preview_url: str | None = None
    duration_ms: int | None = None
    bpm: float | None = None
    key: str | None = None
    image_url: str | None = None
    album: str | None = None
    cosine_score: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Seed:
    track_id: int
    artist: str
    title: str
    spotify_uri: str | None = None


class Source:
    name = "source"

    def available(self) -> bool:
        return True

    def for_seed(self, seed: Seed) -> list[Candidate]:
        return []

    def for_crate(self, crate: dict, seeds: list[Seed]) -> list[Candidate]:
        """Candidates for all seeds. Raises only when every seed failed."""
        out: list[Candidate] = []
        errors: list[Exception] = []
        for s in seeds:
            try:
                out += self.for_seed(s)
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed for %s - %s: %s", self.name, s.artist, s.title, e)
                errors.append(e)
        if errors and len(errors) == len(seeds):
            raise errors[-1]
        return out


def _from_spotify(d: dict, source: str) -> Candidate:
    return Candidate(
        artist=d["artist"], title=d["title"], source=source, spotify_uri=d["spotify_uri"],
        preview_url=d.get("preview_url"), duration_ms=d.get("duration_ms"), bpm=d.get("bpm"),
        key=d.get("key"), image_url=d.get("image_url"), album=d.get("album"),
    )


class SpotifyPlaylistRecs(Source):
    """Spotify's suggested songs for the crate's linked playlist."""

    name = "spotify-recs"

    def for_crate(self, crate: dict, seeds: list[Seed]) -> list[Candidate]:
        out: list[Candidate] = []
        errors: list[Exception] = []
        links = db.rows("SELECT ref FROM crate_links WHERE crate_id=? AND kind='spotify'", (crate.get("id"),))
        for link in links:
            try:
                out += [_from_spotify(d, self.name) for d in spotify.playlist_recommendations(link["ref"])]
            except Exception as e:  # noqa: BLE001
                log.warning("spotify recommendations failed for %s: %s", link["ref"], e)
                errors.append(e)
        if errors and len(errors) == len(links):
            raise errors[-1]
        return out

    def for_seed(self, seed: Seed) -> list[Candidate]:
        return []


class SpotifyRadio(Source):
    name = "spotify-radio"

    def for_seed(self, seed: Seed) -> list[Candidate]:
        uri = seed.spotify_uri
        if not uri:
            hits = spotify.search(seed.artist, seed.title)
            uri = hits[0]["spotify_uri"] if hits else None
        return [_from_spotify(d, self.name) for d in spotify.radio(uri)] if uri else []


class YouTubeMusicRadio(Source):
    name = "ytmusic-radio"

    def __init__(self) -> None:
        self._yt = None

    def _client(self):
        if self._yt is None:
            from ytmusicapi import YTMusic

            self._yt = YTMusic()
        return self._yt

    def for_seed(self, seed: Seed) -> list[Candidate]:
        key = f"ytm:radio:{seed.artist}|{seed.title}".lower()
        cached = db.cache_get(key, 7 * DAY)
        if cached is None:
            yt = self._client()
            hit = yt.search(f"{seed.artist} {seed.title}", filter="songs", limit=1)
            cached = []
            if hit and hit[0].get("videoId"):
                tracks = yt.get_watch_playlist(videoId=hit[0]["videoId"], radio=True, limit=40)["tracks"][1:]
                cached = [
                    {
                        "artist": ", ".join(a["name"] for a in t.get("artists") or []),
                        "title": t.get("title") or "",
                        "youtube_id": t.get("videoId"),
                        "album": (t.get("album") or {}).get("name"),
                    }
                    for t in tracks
                ]
            db.cache_put(key, cached)
        return [Candidate(source=self.name, **c) for c in cached if c["title"]]


class CosineClub(Source):
    """Sound-based neighbours from cosine.club's electronic catalogue (bulk: one call per 50 seeds)."""

    name = "cosine.club"
    base = "https://cosine.club/api/v1"

    def available(self) -> bool:
        return bool(config.get_secret("COSINE_CLUB_API_KEY"))

    def for_crate(self, crate: dict, seeds: list[Seed]) -> list[Candidate]:
        out: list[Candidate] = []
        headers = {"Authorization": f"Bearer {config.get_secret('COSINE_CLUB_API_KEY')}", "Accept": "application/json"}
        for i in range(0, len(seeds), 50):
            chunk = seeds[i : i + 50]
            queries = [f"{s.artist} - {s.title}" for s in chunk]
            key = "cosine:bulk:" + "\n".join(queries).lower()
            results = db.cache_get(key, 7 * DAY)
            if results is None:
                r = _http.post(
                    f"{self.base}/search/bulk", headers=headers,
                    json={"tracks": queries, "similar_limit": 10}, timeout=120,
                )
                r.raise_for_status()
                results = (r.json().get("data") or {}).get("results") or []
                db.cache_put(key, results)
            by_query = {q.lower(): s for q, s in zip(queries, chunk)}
            for res in results:
                found = res.get("track") or {}
                seed = by_query.get((res.get("query") or "").lower())
                # bulk search returns the nearest catalogue track; only trust the same song
                if not found or not seed or not same_song(seed.artist, seed.title, found.get("artist") or "", found.get("track") or ""):
                    continue
                for s in res.get("similar_tracks") or []:
                    raw_score = s.get("score")
                    try:
                        cos_score = float(raw_score) if raw_score is not None else None
                    except (TypeError, ValueError):
                        cos_score = None
                    if cos_score is not None and not math.isfinite(cos_score):
                        cos_score = None
                    out.append(
                        Candidate(
                            artist=s.get("artist") or "", title=s.get("track") or "", source=self.name,
                            youtube_id=s.get("video_id"), cosine_id=s.get("id"),
                            cosine_score=cos_score,
                            extra={"cosine_score": raw_score},
                        )
                    )
        return out

    def for_seed(self, seed: Seed) -> list[Candidate]:
        return self.for_crate({}, [seed])


class LastFm(Source):
    name = "last.fm"

    def available(self) -> bool:
        return bool(config.get_secret("LASTFM_API_KEY"))

    def for_seed(self, seed: Seed) -> list[Candidate]:
        key = f"lastfm:similar:{seed.artist}|{seed.title}".lower()
        cached = db.cache_get(key, 30 * DAY)
        if cached is None:
            r = _http.get(
                "https://ws.audioscrobbler.com/2.0/",
                params={
                    "method": "track.getSimilar", "artist": seed.artist.split(",")[0], "track": seed.title,
                    "autocorrect": 1, "limit": 30, "api_key": config.get_secret("LASTFM_API_KEY"), "format": "json",
                },
                timeout=20,
            )
            r.raise_for_status()
            cached = [
                {"artist": t["artist"]["name"], "title": t["name"]}
                for t in (r.json().get("similartracks") or {}).get("track") or []
            ]
            db.cache_put(key, cached)
        return [Candidate(source=self.name, **c) for c in cached]


def all_sources() -> list[Source]:
    return [s for s in (SpotifyPlaylistRecs(), SpotifyRadio(), YouTubeMusicRadio(), CosineClub(), LastFm()) if s.available()]
