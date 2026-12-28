"""Recommendation sources. Each one proposes candidate tracks for seed tracks and may fail on
its own without breaking the others."""
from __future__ import annotations

import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config, db, spotify
from .music import artists_of, base_title, fold, same_song, version_key

log = logging.getLogger(__name__)
DAY = 86400
_PRESENTS = re.compile(r"\s+(?:presents|pres\.?|pr\.)\s.*$", re.I)  # "Benny Benassi pres. The Biz"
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


class ListenBrainz(Source):
    """Tracks people play in the same listening session (ListenBrainz open data, no key).

    Raw counts put world-famous tracks next to everything, so each count is divided by the square
    root of the artist's total listens."""

    name = "listenbrainz"
    labs = "https://labs.api.listenbrainz.org"
    top_artists = "https://api.listenbrainz.org/1/stats/sitewide/artists"
    # recent listens, and an older data set that covers pre-2020 tracks better
    datasets = {
        "similar-recordings": "session_based_days_7500_session_300_contribution_5_threshold_15_limit_50_skip_30",
        "mlhd-similar-recordings": "session_based_mlhd_session_300_contribution_5_threshold_15_limit_50_skip_30",
    }
    limit = 30
    workers = 3  # the service is slow (5-20 s a call) and shared, so ask gently
    budget = 90  # seconds per run; seeds left over are asked on the next run
    give_up = 3  # failed seeds, with none answered, before the service counts as down

    def __init__(self) -> None:
        self._deadline = math.inf
        self._http = requests.Session()
        self._http.headers["User-Agent"] = _http.headers["User-Agent"]
        # it often drops connections; these calls only read, so repeating a POST is safe
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504], allowed_methods=None)
        self._http.mount("https://", HTTPAdapter(max_retries=retry))

    def _post(self, endpoint: str, query: dict) -> list[dict]:
        if time.monotonic() > self._deadline:
            raise TimeoutError("listenbrainz is too slow right now")
        r = self._http.post(f"{self.labs}/{endpoint}/json", json=[query], timeout=30)
        r.raise_for_status()
        return r.json()

    def _similar(self, recording_ids: list[str]) -> list[list[dict]]:
        return [
            self._post(endpoint, {"recording_mbids": recording_ids, "algorithm": algorithm})
            for endpoint, algorithm in self.datasets.items()
        ]

    def _fetch(self, seed: Seed) -> list[list[dict]]:
        """Similar recordings from each data set."""

        def is_seed(r: dict) -> bool:
            credit = _PRESENTS.sub("", r.get("artist_credit_name") or "")
            return same_song(_PRESENTS.sub("", seed.artist), seed.title, credit, r.get("recording_name"))

        artist = seed.artist.split(",")[0]
        found = self._post("acr-lookup", {"artist_credit_name": artist, "recording_name": seed.title})
        tried = [r["recording_mbid"] for r in found if is_seed(r)][:1]
        lists = self._similar(tried) if tried else []
        if not any(lists):
            # listens may be filed under another release of the song
            found = self._post("recording-search", {"query": f"{artist} {base_title(seed.title)}"})
            others = [r["recording_mbid"] for r in found if is_seed(r) and r["recording_mbid"] not in tried][:5]
            lists = self._similar(others) if others else []
        return lists

    def _artist_listens(self) -> dict[str, int]:
        """Total listens of the 1,000 most played artists, or nothing when unavailable."""
        key = "listenbrainz:artists"
        cached = db.cache_get(key, 30 * DAY)
        if cached is None:
            try:
                r = self._http.get(self.top_artists, params={"count": 1000, "range": "all_time"}, timeout=30)
                r.raise_for_status()
                cached = {}
                for a in r.json()["payload"]["artists"]:
                    cached.setdefault(fold(a["artist_name"]), a["listen_count"])
                db.cache_put(key, cached)
            except (requests.RequestException, KeyError, ValueError) as e:
                log.warning("listenbrainz artist listens unavailable: %s", e)
                cached = db.cache_get(key, math.inf) or {}
        return cached

    def _rank(self, seed: Seed, lists: list[list[dict]], listens: dict[str, int]) -> list[dict]:
        floor = min(listens.values(), default=1)

        def fame(artist: str) -> int:
            names = [fold(artist), *artists_of(artist)]
            return max((listens[n] for n in names if n in listens), default=floor)

        tracks: dict[str, dict] = {}
        scores: dict[str, float] = {}
        for rows in lists:
            top = max((r["score"] for r in rows), default=0)
            for r in rows:
                artist, title = r.get("artist_credit_name") or "", r.get("recording_name") or ""
                if not title or artist == "[unknown]" or top <= 0 or same_song(seed.artist, seed.title, artist, title):
                    continue
                key = version_key(artist, title)
                tracks.setdefault(key, {"artist": artist, "title": title})
                # each data set counts on its own scale
                scores[key] = scores.get(key, 0.0) + r["score"] / top / math.sqrt(fame(artist))
        return [tracks[k] for k in sorted(scores, key=lambda k: -scores[k])[: self.limit]]

    def for_crate(self, crate: dict, seeds: list[Seed]) -> list[Candidate]:
        keys = {s.track_id: f"listenbrainz:similar:{s.artist}|{s.title}".lower() for s in seeds}
        ranked = {s.track_id: db.cache_get(keys[s.track_id], 30 * DAY) for s in seeds}
        missing = [s for s in seeds if ranked[s.track_id] is None]
        listens = self._artist_listens() if missing else {}
        self._deadline = time.monotonic() + self.budget
        errors: list[Exception] = []
        answered: list[int] = []

        def fetch(seed: Seed) -> list[list[dict]] | None:
            if len(errors) >= self.give_up and not answered:
                return None
            try:
                lists = self._fetch(seed)
                answered.append(seed.track_id)
                return lists
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed for %s - %s: %s", self.name, seed.artist, seed.title, e)
                errors.append(e)
                return None

        with ThreadPoolExecutor(self.workers) as pool:
            for seed, lists in zip(missing, pool.map(fetch, missing)):
                if lists is None:
                    continue
                ranked[seed.track_id] = self._rank(seed, lists, listens)
                if listens:  # without them the order is only good enough for this run
                    db.cache_put(keys[seed.track_id], ranked[seed.track_id])
        if errors and all(r is None for r in ranked.values()):
            raise errors[-1]
        return [Candidate(source=self.name, **c) for s in seeds for c in ranked[s.track_id] or []]

    def for_seed(self, seed: Seed) -> list[Candidate]:
        return self.for_crate({}, [seed])


def all_sources() -> list[Source]:
    sources = (SpotifyPlaylistRecs(), SpotifyRadio(), YouTubeMusicRadio(), CosineClub(), LastFm(), ListenBrainz())
    return [s for s in sources if s.available()]
