"""Recommendations: gather candidates from sources, resolve them to previews, rank by fit.

Whole-crate recommendations use `scoring.score_crate_fit` (library-calibrated sound closeness,
per-crate contrastive preference model against rejections/sibling crates/background, robust
median/MAD tempo, acoustic/mood descriptors, and source agreement — no Camelot key penalty).
Single-track Explore (`seed_track_id != 0`) uses `scoring.score_mix_next` (smooth Camelot key
compatibility, tight BPM matching, sound, and descriptors).

Library suggestions blend crate fit with co-listening votes from sources (`library_fit`).
"""
from __future__ import annotations

import json
import logging
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from . import audio, config, db, discovery, scoring, spotify
from .crates import upsert_outside
from .library import find_owned
from .music import parse_version, same_song, same_version, version_key
from .sources import Candidate, Seed, all_sources

log = logging.getLogger(__name__)
MAX_SEEDS = 8
MAX_CANDIDATES = 160
SEED_MEMORY = 6 * 86400  # earlier seeds rejoin a run while their source answers are still cached (7 days)
DAY = 86400
RETRY = "retry: "  # prefix of analysis errors that say nothing about the track, e.g. a network failure
K_NEAREST = scoring.K_NEAREST
COLISTEN_SHARE = scoring.COLISTEN_SHARE
COLISTEN_DECAY = scoring.COLISTEN_DECAY
Profile = scoring.CrateProfile
_http = requests.Session()


# ---------- analysis ----------
def _vec(blob: bytes | None) -> np.ndarray | None:
    return np.frombuffer(blob, dtype=np.float32) if blob else None


def _parse_descriptors(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) and data else None


def _allow_composition_fallback(title: str | None) -> bool:
    _, kind, _ = parse_version(title)
    return kind in ("original", "radio", "extended")


def _deezer_key(artist: str, title: str) -> str:
    return f"deezer:preview:{artist}|{title}".lower()


def _deezer_preview(artist: str, title: str) -> str | None:
    key = _deezer_key(artist, title)
    cached = db.cache_get(key, 30 * DAY)
    if cached or db.cache_get(key, DAY) is not None:  # "no preview" is asked again after a day
        return cached or None
    r = _http.get("https://api.deezer.com/search", params={"q": f"{artist} {title}", "limit": 5}, timeout=15)
    r.raise_for_status()
    body = r.json()
    if "data" not in body:  # Deezer reports its rate limit as a 200 with an error body
        raise requests.RequestException(f"Deezer search failed: {body.get('error')}")
    items = [d for d in body["data"] or [] if d.get("preview")]
    url = ""
    for d in items:
        if same_version(artist, title, (d.get("artist") or {}).get("name", ""), d.get("title", "")):
            url = d["preview"]
            break
    if not url and _allow_composition_fallback(title):
        for d in items:
            if same_song(artist, title, (d.get("artist") or {}).get("name", ""), d.get("title", "")):
                url = d["preview"]
                break
    db.cache_put(key, url)
    return url or None


def preview_for(track: dict) -> str | None:
    if track.get("preview_url"):
        return track["preview_url"]
    url = spotify.track_preview(track["spotify_uri"]) if track.get("spotify_uri") else None
    url = url or _deezer_preview(track["artist"], track["title"])
    if url:
        db.connect().execute("UPDATE tracks SET preview_url=? WHERE id=?", (url, track["id"]))
    return url


def fetch_preview(track: dict) -> Path | None:
    """Downloaded preview of a track. Preview addresses expire, so a refused one is looked up again."""
    url = preview_for(track)
    if not url:
        return None
    try:
        return audio.preview_file(url)
    except requests.HTTPError as e:
        if e.response is None or e.response.status_code not in (403, 404, 410):
            raise
    db.connect().execute("UPDATE tracks SET preview_url=NULL WHERE id=?", (track["id"],))
    db.cache_drop(_deezer_key(track["artist"], track["title"]), f"spotify:preview:{track['spotify_uri']}")
    fresh = preview_for({**track, "preview_url": None})
    return audio.preview_file(fresh) if fresh and fresh != url else None


def analyse_track(track_id: int, need_tempo_key: bool = True) -> bool:
    t = db.one("SELECT * FROM tracks WHERE id=?", (track_id,))
    if not t:
        return False
    try:
        if t["file_path"]:
            res = audio.analyse(
                t["file_path"],
                is_preview=False,
                duration_s=(t["duration_ms"] or 0) / 1000 or None,
                need_tempo_key=not (t["bpm"] and t["key"]),
            )
            source = "file"
        else:
            preview_path = None
            failure: Exception | None = None
            try:
                preview_path = fetch_preview(t)
            except Exception as e:  # noqa: BLE001
                if not t["youtube_id"]:
                    raise
                failure = e
                log.warning("preview fetch failed for %s - %s (%s); trying YouTube excerpt", t["artist"], t["title"], e)
            if preview_path is None and t["youtube_id"]:
                preview_path = discovery.youtube_preview_excerpt(t["youtube_id"], config.cache_dir("previews"))
            if preview_path is None:
                raise failure or RuntimeError("no preview")
            res = audio.analyse(
                preview_path,
                is_preview=True,
                need_tempo_key=need_tempo_key and not (t["bpm"] and t["key"]),
            )
            source = "preview"
        emb = res["embedding"]
        desc_json = json.dumps(res.get("descriptors") or {})
        db.connect().execute(
            "INSERT OR REPLACE INTO analysis (track_id, embedding, emb_source, bpm_est, key_est, descriptors, error, analysed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, NULL, ?)",
            (
                track_id,
                emb.tobytes() if emb is not None else None,
                source,
                res.get("bpm_est"),
                res.get("key_est"),
                desc_json,
                time.time(),
            ),
        )
        return emb is not None
    except Exception as e:  # noqa: BLE001
        message = RETRY + str(e) if isinstance(e, requests.RequestException) else str(e)
        db.connect().execute(
            "INSERT OR REPLACE INTO analysis (track_id, embedding, emb_source, error, analysed_at) VALUES (?, NULL, NULL, ?, ?)",
            (track_id, message[:300], time.time()),
        )
        return False


def ensure_analysis(track_ids: list[int], progress=lambda f, m: None, label: str = "analysing", workers: int = 4) -> None:
    """Analyse tracks that have no result yet. Network failures are tried again every time, and
    tracks without a preview once a day; an unreadable local file is not."""
    have = {
        r["track_id"]
        for r in db.rows(
            "SELECT a.track_id FROM analysis a JOIN tracks t ON t.id=a.track_id WHERE a.embedding IS NOT NULL"
            " OR (a.error NOT LIKE ? AND (t.file_path IS NOT NULL OR a.analysed_at > ?))",
            (RETRY + "%", time.time() - DAY),
        )
    }
    todo = [t for t in dict.fromkeys(track_ids) if t not in have]
    if not todo:
        return
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(analyse_track, todo)):
            if i % 5 == 0:
                progress(i / len(todo), f"{label}: {i}/{len(todo)}")


def analyse_library(progress=lambda f, m: None) -> dict:
    """Embed every owned file. Files that failed because they were missing (a disconnected
    drive) are retried once they are back."""
    import os

    retry = [
        (r["id"],)
        for r in db.rows(
            "SELECT t.id, t.file_path FROM analysis a JOIN tracks t ON t.id=a.track_id"
            " WHERE a.error LIKE 'Error opening%' AND t.file_path IS NOT NULL"
        )
        if os.path.exists(r["file_path"])
    ]
    db.connect().executemany("DELETE FROM analysis WHERE track_id=?", retry)
    ids = [r["id"] for r in db.rows("SELECT id FROM tracks WHERE file_path IS NOT NULL ORDER BY id")]
    ensure_analysis(ids, lambda f, m: progress(f * 0.8, m), "analysing library")
    _fill_tempo_key(lambda f, m: progress(0.8 + f * 0.2, m))
    return library_status()


def _fill_tempo_key(progress=lambda f, m: None) -> int:
    """Estimate tempo and key for owned files analysed earlier that have neither a tag nor an estimate."""
    import os

    todo = [
        r
        for r in db.rows(
            "SELECT t.id, t.file_path, t.duration_ms FROM tracks t JOIN analysis a ON a.track_id=t.id"
            " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL"
            " AND ((t.bpm IS NULL AND a.bpm_est IS NULL) OR (t.key IS NULL AND a.key_est IS NULL)) ORDER BY t.id"
        )
        if os.path.exists(r["file_path"])
    ]
    for i, r in enumerate(todo):
        if i % 5 == 0:
            progress(i / len(todo), f"estimating tempo and key: {i}/{len(todo)}")
        try:
            est = audio.tempo_key(r["file_path"], (r["duration_ms"] or 0) / 1000 or None)
        except Exception as e:  # noqa: BLE001  one unreadable file must not stop the rest
            log.warning("tempo and key failed for %s: %s", r["file_path"], e)
            continue
        db.connect().execute(
            "UPDATE analysis SET bpm_est=COALESCE(?, bpm_est), key_est=COALESCE(?, key_est) WHERE track_id=?",
            (est["bpm_est"], est["key_est"], r["id"]),
        )
    return len(todo)


def library_status() -> dict:
    return db.one(
        "SELECT (SELECT COUNT(*) FROM tracks WHERE file_path IS NOT NULL) owned,"
        " (SELECT COUNT(*) FROM analysis a JOIN tracks t ON t.id=a.track_id WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL) analysed,"
        " (SELECT COUNT(*) FROM analysis a JOIN tracks t ON t.id=a.track_id WHERE t.file_path IS NOT NULL AND a.error LIKE 'Error opening%') missing,"
        " (SELECT COUNT(*) FROM analysis a JOIN tracks t ON t.id=a.track_id WHERE t.file_path IS NOT NULL AND a.error IS NOT NULL AND a.error NOT LIKE 'Error opening%') failed"
    )


# ---------- profiles and scoring ----------
def _features(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    out = {}
    unique_ids = list(dict.fromkeys(ids))
    for i in range(0, len(unique_ids), 500):
        chunk = unique_ids[i : i + 500]
        for r in db.rows(
            f"SELECT t.id, t.bpm, t.key, a.embedding, a.bpm_est, a.key_est, a.descriptors"
            f" FROM tracks t LEFT JOIN analysis a ON a.track_id=t.id"
            f" WHERE t.id IN ({','.join('?' * len(chunk))})",
            chunk,
        ):
            out[r["id"]] = {
                "vec": _vec(r["embedding"]),
                "bpm": r["bpm"] or r["bpm_est"],
                "key": r["key"] or r["key_est"],
                "descriptors": _parse_descriptors(r["descriptors"]),
            }
    return out


_sample: dict = {}


def _library_sample(n: int = 1500) -> np.ndarray | None:
    """Random owned-track embeddings, cached until the analysed count or DB path changes."""
    path_key = str(config.db_path())
    count = db.one("SELECT COUNT(*) n FROM analysis WHERE embedding IS NOT NULL")["n"]
    if _sample.get("key") != (path_key, count):
        vs = [
            _vec(r["embedding"])
            for r in db.rows(
                "SELECT a.embedding FROM analysis a JOIN tracks t ON t.id=a.track_id"
                " WHERE a.embedding IS NOT NULL AND t.file_path IS NOT NULL ORDER BY RANDOM() LIMIT ?",
                (n,),
            )
        ]
        _sample.update(key=(path_key, count), V=np.stack(vs) if len(vs) >= 50 else None)
    return _sample["V"]


def _closeness(vecs: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Mean similarity of each row of `others` to its K nearest profile tracks."""
    return scoring.closeness(vecs, others, k_nearest=K_NEAREST)


def _fit_crate_contrastive(
    crate_id: int, track_ids: list[int], max_background: int = 200
) -> scoring.ContrastiveModel | None:
    """Fit a per-crate contrastive classifier from crate+kept positives vs rejected/sibling/background negatives."""
    kept_ids = [
        r["track_id"]
        for r in db.rows("SELECT track_id FROM decisions WHERE crate_id=? AND decision='keep'", (crate_id,))
    ]
    pos_ids = list(dict.fromkeys([*track_ids, *kept_ids]))
    pos_set = set(pos_ids)

    rej_ids = [
        r["track_id"]
        for r in db.rows("SELECT track_id FROM decisions WHERE crate_id=? AND decision='reject'", (crate_id,))
        if r["track_id"] not in pos_set
    ]
    rej_set = set(rej_ids)

    sib_ids = [
        r["track_id"]
        for r in db.rows(
            "SELECT DISTINCT ct.track_id FROM crate_tracks ct JOIN analysis a ON a.track_id=ct.track_id"
            " WHERE ct.crate_id!=? AND a.embedding IS NOT NULL",
            (crate_id,),
        )
        if r["track_id"] not in pos_set and r["track_id"] not in rej_set
    ]
    sib_set = set(sib_ids)

    exclude_bg = pos_set | rej_set | sib_set
    all_bg = [
        r["id"]
        for r in db.rows(
            "SELECT t.id FROM tracks t JOIN analysis a ON a.track_id=t.id"
            " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL ORDER BY t.id"
        )
        if r["id"] not in exclude_bg
    ]
    rng = random.Random(crate_id)
    bg_ids = rng.sample(all_bg, min(max_background, len(all_bg))) if all_bg else []

    feats = _features([*pos_ids, *rej_ids, *sib_ids, *bg_ids])

    def _to_vecs(ids: list[int]) -> list[np.ndarray]:
        return [
            scoring.build_feature_vector(f["vec"], f["descriptors"], f["bpm"])
            for tid in ids
            if (f := feats.get(tid)) and f["vec"] is not None
        ]

    pos_f = _to_vecs(pos_ids)
    if not pos_f:
        return None
    return scoring.fit_contrastive_model(
        pos_f,
        rejected=_to_vecs(rej_ids),
        sibling_crate=_to_vecs(sib_ids),
        background=_to_vecs(bg_ids),
    )


def profile(track_ids: list[int], *, crate_id: int | None = None) -> scoring.CrateProfile | None:
    feats = _features(track_ids)
    rows = [feats[t] for t in dict.fromkeys(track_ids) if t in feats and feats[t]["vec"] is not None]
    if not rows:
        return None
    V = np.stack([f["vec"] for f in rows])
    bpms = [f["bpm"] for f in feats.values() if f["bpm"]]
    keys = [f["key"] for f in feats.values() if f["key"]]
    descs = [f["descriptors"] for f in rows]
    contrastive = _fit_crate_contrastive(crate_id, track_ids) if crate_id is not None else None
    return scoring.build_profile(
        V,
        bpms,
        keys,
        _library_sample(),
        descriptors=descs,
        contrastive_model=contrastive,
    )


def colisten(votes: float) -> float:
    """0 for a track no source named, rising towards 1 the more often sources name it."""
    return scoring.colisten_score(votes)


def library_fit(fit: float, votes: float) -> float:
    """Blend sound/crate fit with co-listening for an owned track."""
    return scoring.library_fit(fit, votes)


def score(
    p: scoring.CrateProfile,
    vec: np.ndarray,
    bpm: float | None,
    key: str | None,
    n_sources: int | None,
    *,
    mode: str = "auto",
    descriptors: dict[str, float] | None = None,
) -> dict:
    resolved = ("mix_next" if len(p.vecs) == 1 else "crate_fit") if mode == "auto" else mode
    if resolved == "mix_next":
        return scoring.score_mix_next(p, vec, bpm, key, n_sources, descriptors=descriptors)
    if resolved == "crate_fit":
        return scoring.score_crate_fit(p, vec, bpm, n_sources, descriptors=descriptors)
    raise ValueError(f"unknown scoring mode: {mode}")


# ---------- candidates ----------
def pick_seeds(track_ids: list[int], n: int | None = None, *, crate_id: int | None = None) -> list[Seed]:
    """Spread seeds over the crate's dense clusters: PAM k-medoids on cosine embeddings.

    With a `crate_id`, each run asks about tracks that earlier runs did not, and the recent earlier
    seeds come after them, so their cached answers keep counting.
    """
    if n is None:
        n = MAX_SEEDS
    if not track_ids:
        return []
    unique_ids = list(dict.fromkeys(track_ids))
    feats = _features(unique_ids)
    meta: dict[int, dict] = {}
    for i in range(0, len(unique_ids), 500):
        chunk = unique_ids[i : i + 500]
        for r in db.rows(
            f"SELECT id, artist, title, spotify_uri FROM tracks WHERE id IN ({','.join('?' * len(chunk))})",
            chunk,
        ):
            meta[r["id"]] = r
    vecs = {t: f["vec"] for t, f in feats.items() if f.get("vec") is not None}
    if crate_id is None:
        chosen = discovery.pick_medoid_seeds(unique_ids, vecs, n=n)
    else:
        last_used = {
            r["track_id"]: r["used_at"]
            for r in db.rows("SELECT track_id, used_at FROM crate_seeds WHERE crate_id=?", (crate_id,))
        }
        chosen = discovery.pick_rotating_seeds(unique_ids, vecs, last_used, n)
        recent = time.time() - SEED_MEMORY
        chosen += [t for t in unique_ids if t not in chosen and last_used.get(t, 0) > recent]
    return [Seed(t, meta[t]["artist"], meta[t]["title"], meta[t]["spotify_uri"]) for t in chosen if t in meta]


def _remember_seeds(crate_id: int, seeds: list[Seed]) -> None:
    """Note newly asked seeds. A seed answered from cache keeps its date, so it expires with the cache."""
    now = time.time()
    with db.tx() as conn:
        conn.executemany(
            "INSERT INTO crate_seeds (crate_id, track_id, used_at) VALUES (?, ?, ?)"
            " ON CONFLICT (crate_id, track_id) DO UPDATE SET used_at=excluded.used_at WHERE used_at<=?",
            [(crate_id, s.track_id, now, now - SEED_MEMORY) for s in seeds],
        )


def _split_heard(groups: dict[str, list[Candidate]]) -> tuple[dict[str, list[Candidate]], dict[str, list[Candidate]]]:
    """Candidates already analysed in an earlier run, and new ones. Only new ones cost a preview."""
    heard: set[str] = set()
    keys = list(groups)
    for i in range(0, len(keys), 500):
        chunk = keys[i : i + 500]
        heard |= {
            r["version_key"]
            for r in db.rows(
                "SELECT DISTINCT t.version_key FROM tracks t JOIN analysis a ON a.track_id=t.id"
                f" WHERE (a.error IS NULL OR a.error NOT LIKE '{RETRY}%') AND t.version_key IN ({','.join('?' * len(chunk))})",
                chunk,
            )
        }
    return {k: v for k, v in groups.items() if k in heard}, {k: v for k, v in groups.items() if k not in heard}


def gather(crate: dict, seeds: list[Seed], crate_level: bool, progress) -> tuple[dict[str, list[Candidate]], list[str]]:
    """Candidates grouped by version-aware identity (so remixes and extended mixes stay distinct),
    and the sources that failed. Raises when failures leave no candidates at all."""
    failed: list[str] = []
    groups: dict[str, list[Candidate]] = defaultdict(list)
    sources = all_sources()
    for i, src in enumerate(sources):
        progress(0.05 + 0.25 * i / len(sources), f"asking {src.name}")
        try:
            cands = src.for_crate(crate, seeds) if crate_level else [c for s in seeds for c in src.for_seed(s)]
        except Exception as e:  # noqa: BLE001  one source down must not stop the others
            log.warning("source %s failed: %s", src.name, e)
            failed.append(src.name)
            continue
        for c in cands:
            if c.title:
                groups[version_key(c.artist, c.title)].append(c)
    if failed and not groups:
        raise RuntimeError(f"No source returned tracks, so the earlier suggestions were kept. Failed: {', '.join(failed)}")
    return groups, failed


def _resolve_group(cands: list[Candidate]) -> dict | None:
    """Merge metadata across candidate proposals for one version without querying Spotify eagerly."""
    return discovery.candidate_to_track_dict(cands) if cands else None


def recommend(crate_id: int, seed_track_id: int = 0, progress=lambda f, m: None) -> dict:
    """Outside and library recommendations for a crate, or for one explored track (seed)."""
    crate = db.one("SELECT * FROM crates WHERE id=?", (crate_id,))
    if not crate:
        raise ValueError("no such crate")
    crate_ids = [r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (crate_id,))]
    if not crate_ids and not seed_track_id:
        raise ValueError("the crate is empty; sync it or add tracks first")
    progress(0.02, "analysing crate tracks")
    ensure_analysis(
        crate_ids + ([seed_track_id] if seed_track_id else []),
        lambda f, m: progress(0.02 + f * 0.03, m),
        "analysing crate",
    )
    crate_profile = profile(crate_ids, crate_id=crate_id) if crate_ids else None
    target = profile([seed_track_id]) if seed_track_id else crate_profile
    if target is None:
        raise ValueError("no crate track could be analysed (no local file or preview)")

    if seed_track_id:
        s = db.one("SELECT id, artist, title, spotify_uri FROM tracks WHERE id=?", (seed_track_id,))
        seeds = [Seed(s["id"], s["artist"], s["title"], s["spotify_uri"])]
    else:
        seeds = pick_seeds(crate_ids, crate_id=crate_id)
    groups, failed_sources = gather(crate, seeds, crate_level=not seed_track_id, progress=progress)
    if groups and not seed_track_id:
        _remember_seeds(crate_id, seeds)
    vote_scale = scoring.vote_scale(len(seeds))

    excluded = set(crate_ids) | ({seed_track_id} if seed_track_id else set()) | {
        r["track_id"] for r in db.rows("SELECT track_id FROM decisions WHERE crate_id=?", (crate_id,))
    }
    excluded_versions = {
        r["version_key"]
        for r in db.rows(
            f"SELECT version_key FROM tracks WHERE id IN ({','.join('?' * len(excluded))})", list(excluded)
        )
        if r["version_key"]
    } if excluded else set()

    # owned tracks the sources name become library suggestions; the rest are outside candidates
    named: dict[int, set[str]] = {}
    votes: dict[int, int] = defaultdict(int)
    outside_groups: dict[str, list[Candidate]] = {}
    for k, v in groups.items():
        if k in excluded_versions:
            continue
        tid = find_owned(v[0].artist, v[0].title, v[0].duration_ms, exact_version=True)
        if tid is None:
            outside_groups[k] = v
        elif tid not in excluded:
            named.setdefault(tid, set()).update(c.source for c in v)
            votes[tid] += len(v)
    heard_groups, new_groups = _split_heard(outside_groups)
    ranked_groups = [
        *discovery.select_candidates_with_quotas(new_groups, max_total=MAX_CANDIDATES, min_per_source=25),
        *heard_groups.items(),
    ]

    progress(0.3, f"resolving {len(ranked_groups)} candidates")
    resolved: list[tuple[dict, set[str], float | None]] = []
    for i, (_k, cands) in enumerate(ranked_groups):
        d = _resolve_group(cands)
        if d:
            resolved.append((d, {c.source for c in cands}, discovery.best_cosine_score(cands)))
        if i % 10 == 0:
            progress(0.3 + 0.25 * i / max(len(ranked_groups), 1), f"resolving candidates: {i}/{len(ranked_groups)}")

    cand_ids: dict[int, set[str]] = {}
    cand_cosine: dict[int, float] = {}
    conn = db.connect()
    with db.tx(conn):
        for d, srcs, cos_score in resolved:
            tid = upsert_outside(d, conn)
            cand_ids.setdefault(tid, set()).update(srcs)
            if cos_score is not None:
                prev = cand_cosine.get(tid)
                if prev is None or cos_score > prev:
                    cand_cosine[tid] = cos_score
    owned = {
        r["id"]
        for r in db.rows(
            f"SELECT id FROM tracks WHERE file_path IS NOT NULL AND id IN ({','.join('?' * len(cand_ids))})",
            list(cand_ids),
        )
    } if cand_ids else set()
    outside = {t: s for t, s in cand_ids.items() if t not in owned and t not in excluded}

    progress(0.55, f"listening to {len(outside)} previews")
    ensure_analysis(list(outside), lambda f, m: progress(0.55 + f * 0.35, m), "analysing previews")

    now = time.time()
    feats = _features(list(outside))
    out_rows = []
    for tid, srcs in outside.items():
        f = feats.get(tid)
        if not f or f["vec"] is None:
            sc = discovery.cosine_fallback_score(cand_cosine.get(tid), len(srcs))
            if sc is None:
                continue
            crate_fit = sc["score"]
        elif seed_track_id:
            sc = scoring.score_mix_next(
                target, f["vec"], f["bpm"], f["key"], len(srcs), descriptors=f["descriptors"]
            )
            crate_fit = (
                scoring.score_crate_fit(
                    crate_profile, f["vec"], f["bpm"], len(srcs), descriptors=f["descriptors"]
                )["score"]
                if crate_profile
                else sc["score"]
            )
        else:
            sc = scoring.score_crate_fit(
                target, f["vec"], f["bpm"], len(srcs), descriptors=f["descriptors"]
            )
            crate_fit = sc["score"]
        out_rows.append(
            (
                crate_id,
                seed_track_id,
                tid,
                "outside",
                sc["score"],
                sc["sound"],
                sc["tempo"],
                sc["key"],
                sc["agreement"],
                crate_fit,
                json.dumps(sorted(srcs)),
                now,
            )
        )

    if outside and not out_rows and db.one(
        f"SELECT 1 FROM analysis WHERE error LIKE ? AND track_id IN ({','.join('?' * len(outside))}) LIMIT 1",
        [RETRY + "%", *outside],
    ):
        raise RuntimeError("No preview could be downloaded, so the earlier suggestions were kept")

    progress(0.9, "ranking library tracks")
    ensure_analysis(list(named), lambda f, m: progress(0.9 + f * 0.05, m), "analysing library tracks")
    lib_rows = []
    lib = db.rows(
        "SELECT t.id, t.bpm, t.key, a.embedding, a.bpm_est, a.key_est, a.descriptors"
        " FROM tracks t JOIN analysis a ON a.track_id=t.id"
        " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL"
    )
    lib = [r for r in lib if r["id"] not in excluded]
    if lib:
        V = np.stack([_vec(r["embedding"]) for r in lib])
        lib_descs = [_parse_descriptors(r["descriptors"]) for r in lib]
        lib_bpms = [r["bpm"] or r["bpm_est"] for r in lib]
        top = set(np.argsort(-_closeness(target.vecs, V))[:300].tolist())
        if not seed_track_id and target.contrastive_model is not None and len(lib) > 300:
            lib_feats = np.stack(
                [scoring.build_feature_vector(V[i], lib_descs[i], lib_bpms[i]) for i in range(len(lib))]
            )
            top |= set(np.argsort(-target.contrastive_model.predict_batch(lib_feats))[:150].tolist())
        top |= {j for j, r in enumerate(lib) if r["id"] in named}
        for j in top:
            r = lib[j]
            n = votes.get(r["id"], 0) * vote_scale
            bpm, key, desc = lib_bpms[j], r["key"] or r["key_est"], lib_descs[j]
            if seed_track_id:
                sc = scoring.score_mix_next(target, V[j], bpm, key, None, descriptors=desc)
                fit = library_fit(sc["score"], n)
                crate_fit = (
                    library_fit(
                        scoring.score_crate_fit(crate_profile, V[j], bpm, None, descriptors=desc)["score"], n
                    )
                    if crate_profile
                    else fit
                )
            else:
                sc = scoring.score_crate_fit(target, V[j], bpm, None, descriptors=desc)
                fit = library_fit(sc["score"], n)
                crate_fit = fit
            lib_rows.append(
                (
                    crate_id,
                    seed_track_id,
                    r["id"],
                    "library",
                    round(fit, 4),
                    sc["sound"],
                    sc["tempo"],
                    sc["key"],
                    round(colisten(n), 4) if n else None,
                    round(crate_fit, 4),
                    json.dumps(sorted(named.get(r["id"], ()))),
                    now,
                )
            )

    out_rows = _diversify(out_rows)
    lib_rows = _diversify(lib_rows)
    with db.tx(conn):
        conn.execute("DELETE FROM recommendations WHERE crate_id=? AND seed_id=?", (crate_id, seed_track_id))
        conn.executemany(
            "INSERT OR REPLACE INTO recommendations"
            " (crate_id, seed_id, track_id, scope, score, sound, tempo, key, agreement, crate_fit, sources, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            out_rows + lib_rows,
        )
    return {
        "outside": len(out_rows),
        "library": len(lib_rows),
        "seeds": [f"{s.artist} - {s.title}" for s in seeds],
        "failed_sources": failed_sources,
    }


ARTIST_DECAY = 0.9


def _diversify(rows: list[tuple]) -> list[tuple]:
    """Discovery is by sound, not by artist: each further track by the same artist scores a bit lower."""
    ids = [r[2] for r in rows]
    artist = {
        r["id"]: (r["composition_key"] or r["song_key"] or "").split("|")[0]
        for r in db.rows(
            f"SELECT id, composition_key, song_key FROM tracks WHERE id IN ({','.join('?' * len(ids))})", ids
        )
    } if ids else {}
    seen: dict[str, int] = defaultdict(int)
    out = []
    for r in sorted(rows, key=lambda r: -r[4]):
        a = artist.get(r[2], "")
        out.append((*r[:4], round(r[4] * ARTIST_DECAY ** seen[a], 4), *r[5:]))
        seen[a] += 1
    return out


# ---------- evaluation ----------
def _cached_colisten_votes(seed_ids: list[int]) -> dict[int, dict[int, int]]:
    """Build per-seed co-listening votes from cached radio/similar entries in SQLite (zero network calls)."""
    if not seed_ids:
        return {}
    unique_seeds = list(dict.fromkeys(seed_ids))
    seed_meta = db.rows(
        f"SELECT id, artist, title, spotify_uri FROM tracks WHERE id IN ({','.join('?' * len(unique_seeds))})",
        unique_seeds,
    )
    key_to_seeds: dict[str, list[int]] = defaultdict(list)
    for s in seed_meta:
        sid = int(s["id"])
        if s["spotify_uri"]:
            key_to_seeds[f"spotify:radio:{s['spotify_uri']}"].append(sid)
        if s["artist"] or s["title"]:
            artist_title = f"{s['artist']}|{s['title']}".lower()
            key_to_seeds[f"ytm:radio:{artist_title}"].append(sid)
            key_to_seeds[f"lastfm:similar:{artist_title}"].append(sid)
            key_to_seeds[f"listenbrainz:similar:{artist_title}"].append(sid)
    if not key_to_seeds:
        return {}

    keys = list(key_to_seeds)
    cache_rows = []
    for i in range(0, len(keys), 500):
        chunk = keys[i : i + 500]
        cache_rows.extend(
            db.rows(f"SELECT key, value FROM cache WHERE key IN ({','.join('?' * len(chunk))})", chunk)
        )
    if not cache_rows:
        return {}

    conn = db.connect()
    votes_by_seed: dict[int, dict[int, int]] = {}
    for row in cache_rows:
        try:
            items = json.loads(row["value"])
        except (TypeError, ValueError):
            continue
        if not isinstance(items, list):
            continue
        matched_ids: list[int] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = item.get("title") or ""
            if not title:
                continue
            tid = find_owned(
                item.get("artist") or "",
                title,
                item.get("duration_ms"),
                exact_version=True,
                conn=conn,
            )
            if tid is not None:
                matched_ids.append(tid)
        if not matched_ids:
            continue
        for sid in key_to_seeds[row["key"]]:
            bucket = votes_by_seed.setdefault(sid, {})
            for tid in matched_ids:
                if tid != sid:
                    bucket[tid] = bucket.get(tid, 0) + 1
    return votes_by_seed


def holdout(crate_id: int, fraction: float = 0.2, top_n: int = 20, rounds: int = 5) -> dict:
    """Hide part of the crate's owned tracks and check where the full ranking puts them."""
    owned = [
        r["track_id"]
        for r in db.rows(
            "SELECT ct.track_id FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id JOIN analysis a ON a.track_id=t.id"
            " WHERE ct.crate_id=? AND t.file_path IS NOT NULL AND a.embedding IS NOT NULL",
            (crate_id,),
        )
    ]
    owned_set = set(owned)
    extras = [
        r["track_id"]
        for r in db.rows(
            "SELECT ct.track_id FROM crate_tracks ct JOIN analysis a ON a.track_id=ct.track_id"
            " WHERE ct.crate_id=? AND a.embedding IS NOT NULL",
            (crate_id,),
        )
        if r["track_id"] not in owned_set
    ]
    rejected_ids = [
        r["track_id"]
        for r in db.rows(
            "SELECT d.track_id FROM decisions d JOIN analysis a ON a.track_id=d.track_id"
            " WHERE d.crate_id=? AND d.decision='reject' AND a.embedding IS NOT NULL",
            (crate_id,),
        )
    ]
    sibling_ids = [
        r["track_id"]
        for r in db.rows(
            "SELECT DISTINCT ct.track_id FROM crate_tracks ct JOIN analysis a ON a.track_id=ct.track_id"
            " WHERE ct.crate_id!=? AND a.embedding IS NOT NULL",
            (crate_id,),
        )
    ]

    lib = db.rows(
        "SELECT t.id, t.bpm, t.key, t.file_path, a.embedding, a.bpm_est, a.key_est, a.descriptors"
        " FROM tracks t JOIN analysis a ON a.track_id=t.id"
        " WHERE t.file_path IS NOT NULL AND a.embedding IS NOT NULL"
    )
    tracks: dict[int, dict] = {
        r["id"]: {
            "vec": _vec(r["embedding"]),
            "bpm": r["bpm"] or r["bpm_est"],
            "key": r["key"] or r["key_est"],
            "descriptors": _parse_descriptors(r["descriptors"]),
            "owned": True,
        }
        for r in lib
    }

    extra_needed = [t for t in dict.fromkeys([*extras, *rejected_ids, *sibling_ids]) if t not in tracks]
    if extra_needed:
        for i in range(0, len(extra_needed), 500):
            chunk = extra_needed[i : i + 500]
            for r in db.rows(
                f"SELECT t.id, t.bpm, t.key, t.file_path, a.embedding, a.bpm_est, a.key_est, a.descriptors"
                f" FROM tracks t JOIN analysis a ON a.track_id=t.id"
                f" WHERE a.embedding IS NOT NULL AND t.id IN ({','.join('?' * len(chunk))})",
                chunk,
            ):
                tracks[r["id"]] = {
                    "vec": _vec(r["embedding"]),
                    "bpm": r["bpm"] or r["bpm_est"],
                    "key": r["key"] or r["key_est"],
                    "descriptors": _parse_descriptors(r["descriptors"]),
                    "owned": bool(r["file_path"]),
                }

    votes_by_seed = _cached_colisten_votes([*owned, *extras])
    return scoring.evaluate_holdout(
        owned,
        tracks,
        extra_crate_ids=extras,
        rejected_ids=rejected_ids,
        sibling_ids=sibling_ids,
        colisten_votes=votes_by_seed or None,
        fraction=fraction,
        top_n=top_n,
        rounds=rounds,
        seed=crate_id,
        min_owned=5,
        min_library=100,
    )
