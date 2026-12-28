"""Discovery pipeline building blocks: k-medoids seed selection, stratified per-source
candidate quotas, YouTube audio excerpt fetching, cosine.club fallback scoring, and lazy
Spotify metadata resolution."""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .music import same_song
from .sources import Candidate

log = logging.getLogger(__name__)

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NON_AUDIO_SUFFIXES = frozenset({
    ".part", ".tmp", ".ytdl", ".info", ".json", ".txt",
    ".jpg", ".jpeg", ".png", ".webp", ".vtt", ".srt", ".lrc", ".description",
})
_SECTION_FALLBACK_MARKERS = ("ffmpeg", "download-sections", "section", "unrecognized", "no such option", "empty")

# Conservative mapping for unpreviewed cosine.club tracks (same Discogs-EffNet space).
# Relative weights mirror recommend.WEIGHTS sound (0.6) vs agreement (0.15) -> 0.8 / 0.2.
COSINE_FALLBACK_LO = 0.5
COSINE_FALLBACK_HI = 1.0
COSINE_FALLBACK_DISCOUNT = 0.85
COSINE_SOUND_WEIGHT = 0.8
COSINE_AGREEMENT_WEIGHT = 0.2

_MAX_FASTPAM_POINTS = 2000
_MAX_PAM_ITERS = 25


# ---------- helpers ----------
def best_cosine_score(cands: Iterable[Candidate]) -> float | None:
    """Return the highest finite cosine.club similarity score among candidates, if any."""
    best: float | None = None
    for c in cands:
        raw = c.cosine_score if c.cosine_score is not None else (c.extra or {}).get("cosine_score")
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if best is None or val > best:
            best = val
    return best


def _score_sort_key(val: float | None) -> tuple[int, float]:
    """Sort key placing higher finite scores first and None last."""
    return (0, -val) if val is not None else (1, 0.0)


# ---------- k-medoids seed selection ----------
def _pam_build(D: np.ndarray, n: int) -> list[int]:
    """Deterministic PAM BUILD initialization minimizing total distance to chosen medoids."""
    first = int(np.argmin(D.sum(axis=1)))
    medoids = [first]
    d_nearest = D[:, first].copy()
    for _ in range(1, n):
        gains = np.maximum(0.0, d_nearest[None, :] - D).sum(axis=1)
        gains[medoids] = -np.inf
        nxt = int(np.argmax(gains))
        medoids.append(nxt)
        np.minimum(d_nearest, D[:, nxt], out=d_nearest)
    return medoids


def _fastpam_swap(D: np.ndarray, medoids: list[int], max_iter: int = _MAX_PAM_ITERS) -> list[int]:
    """Exact FastPAM SWAP refinement: iteratively apply the best improving medoid swap."""
    m = D.shape[0]
    k = len(medoids)
    medoid_arr = np.array(medoids, dtype=np.intp)
    rows = np.arange(m)

    for _ in range(max_iter):
        dm = D[:, medoid_arr]
        order = np.argsort(dm, axis=1, kind="stable")
        nearest_slot = order[:, 0]
        second_slot = order[:, 1]
        d1 = dm[rows, nearest_slot]
        d2 = dm[rows, second_slot]

        gain1 = np.maximum(0.0, d1[None, :] - D)
        base_gain = gain1.sum(axis=1)

        delta = np.empty((k, m), dtype=np.float64)
        for r in range(k):
            members = np.flatnonzero(nearest_slot == r)
            if members.size == 0:
                delta[r, :] = -base_gain
                continue
            removal_loss = float((d2[members] - d1[members]).sum())
            extra_gain = (np.maximum(0.0, d2[members][None, :] - D[:, members]) - gain1[:, members]).sum(axis=1)
            delta[r, :] = removal_loss - base_gain - extra_gain

        delta[:, medoid_arr] = np.inf
        flat_idx = int(np.argmin(delta))
        best_r, best_x = divmod(flat_idx, m)
        if delta[best_r, best_x] >= -1e-9:
            break
        medoid_arr[best_r] = best_x

    return medoid_arr.tolist()


def _voronoi_refine(D: np.ndarray, medoids: list[int], max_iter: int = _MAX_PAM_ITERS) -> list[int]:
    """Alternate cluster assignment and intra-cluster medoid updates for large crates."""
    medoid_arr = np.array(medoids, dtype=np.intp)
    k = len(medoids)

    for _ in range(max_iter):
        nearest_slot = np.argmin(D[:, medoid_arr], axis=1)
        changed = False
        used = set(medoid_arr.tolist())
        for r in range(k):
            members = np.flatnonzero(nearest_slot == r)
            if members.size <= 1:
                continue
            sub = D[np.ix_(members, members)]
            costs = sub.sum(axis=1)
            old = int(medoid_arr[r])
            used.discard(old)
            for local_idx in np.argsort(costs, kind="stable"):
                cand = int(members[local_idx])
                if cand not in used:
                    if cand != old:
                        medoid_arr[r] = cand
                        changed = True
                    used.add(cand)
                    break
            else:
                used.add(old)
        if not changed:
            break

    return medoid_arr.tolist()


def pick_medoid_seeds(track_ids: list[int], vecs: dict[int, np.ndarray], n: int = 8) -> list[int]:
    """Select up to `n` representative seed tracks using deterministic PAM k-medoids on cosine
    distance so seeds land inside dense crate clusters rather than extreme outliers.

    When fewer than `n` tracks have valid embeddings, returns all embedded tracks plus a
    deterministic sample of the remaining tracks up to `n`.
    """
    if n <= 0 or not track_ids:
        return []

    unique_ids = list(dict.fromkeys(track_ids))
    with_vec: list[int] = []
    normed: list[np.ndarray] = []
    without_vec: list[int] = []

    for tid in unique_ids:
        v = vecs.get(tid)
        if v is not None:
            arr = np.asarray(v, dtype=np.float32).ravel()
            if arr.size > 0:
                norm = float(np.linalg.norm(arr))
                if math.isfinite(norm) and norm > 0.0:
                    with_vec.append(tid)
                    normed.append(arr / norm)
                    continue
        without_vec.append(tid)

    if len(with_vec) <= n:
        need = min(n - len(with_vec), len(without_vec))
        if need <= 0:
            return list(with_vec)
        seed_bytes = hashlib.sha256(",".join(map(str, unique_ids)).encode()).digest()[:8]
        rng = random.Random(int.from_bytes(seed_bytes, "big"))
        return with_vec + rng.sample(without_vec, need)

    V = np.stack(normed)
    D = (1.0 - (V @ V.T)).astype(np.float64)
    D = 0.5 * (D + D.T)
    np.clip(D, 0.0, 2.0, out=D)
    np.fill_diagonal(D, 0.0)

    medoids = _pam_build(D, n)
    if n > 1:
        if D.shape[0] <= _MAX_FASTPAM_POINTS:
            medoids = _fastpam_swap(D, medoids)
        else:
            medoids = _voronoi_refine(D, medoids)

    # Order medoids deterministically by descending cluster size (primary vibe first).
    nearest_slot = np.argmin(D[:, medoids], axis=1)
    counts = np.bincount(nearest_slot, minlength=n)
    ordered_slots = sorted(range(n), key=lambda s: (-int(counts[s]), medoids[s]))
    return [with_vec[medoids[s]] for s in ordered_slots]


def pick_rotating_seeds(
    track_ids: list[int], vecs: dict[int, np.ndarray], last_used: dict[int, float], n: int = 8
) -> list[int]:
    """Up to `n` seeds that move through the crate run by run.

    The first run gets the medoids. Later runs take, from each of the same clusters, the unused track
    closest to its medoid, so every run still covers the whole crate. Spare places go to other unused
    tracks, then to the ones used longest ago.
    """
    medoids = pick_medoid_seeds(track_ids, vecs, n)
    if not any(t in last_used for t in track_ids):
        return medoids
    unique_ids = list(dict.fromkeys(track_ids))
    centres = [(m, _unit_vec(vecs.get(m))) for m in medoids]
    centres = [(m, v) for m, v in centres if v is not None]
    clusters: dict[int, list[tuple[float, int]]] = {m: [] for m, _ in centres}
    loose: list[int] = []
    for tid in unique_ids:
        if tid in last_used:
            continue
        v = _unit_vec(vecs.get(tid))
        if v is None or not centres:
            loose.append(tid)
            continue
        sims = [float(v @ c) if v.size == c.size else -1.0 for _, c in centres]
        best = int(np.argmax(sims))
        clusters[centres[best][0]].append((-sims[best], tid))
    queues = [[tid for _, tid in sorted(members)] for members in clusters.values()]
    chosen: list[int] = []
    for depth in range(max((len(q) for q in queues), default=0)):
        chosen += [q[depth] for q in queues if depth < len(q)]
    chosen += loose
    chosen += sorted((t for t in unique_ids if t in last_used), key=lambda t: (last_used[t], t))
    return chosen[: max(n, 0)]


def _unit_vec(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr)) if arr.size else 0.0
    return arr / norm if math.isfinite(norm) and norm > 0.0 else None


# ---------- stratified per-source candidate selection ----------
def select_candidates_with_quotas(
    groups: dict[str, list[Candidate]],
    max_total: int = 160,
    min_per_source: int = 25,
) -> list[tuple[str, list[Candidate]]]:
    """Select up to `max_total` candidate groups while guaranteeing per-source representation
    so multi-source mainstream overlaps never starve unique digging sources.
    """
    if max_total <= 0 or not groups:
        return []

    meta: dict[str, tuple[int, int, float | None]] = {}
    by_source: dict[str, list[str]] = defaultdict(list)

    for key, cands in groups.items():
        if not cands:
            continue
        srcs = {c.source for c in cands if c.source}
        n_srcs = len(srcs)
        occ = len(cands)
        cos = best_cosine_score(cands)
        meta[key] = (n_srcs, occ, cos)
        for src in srcs:
            by_source[src].append(key)

    if not meta:
        return []

    def source_rank_key(k: str) -> tuple:
        n_srcs, occ, cos = meta[k]
        return (-n_srcs, _score_sort_key(cos), -occ, k)

    def global_rank_key(k: str) -> tuple:
        n_srcs, occ, cos = meta[k]
        return (-n_srcs, -occ, _score_sort_key(cos), k)

    num_sources = len(by_source)
    if num_sources == 0 or min_per_source <= 0:
        quota = 0
    elif num_sources * min_per_source > max_total:
        quota = max_total // num_sources
    else:
        quota = min_per_source

    selected_keys: set[str] = set()
    if quota > 0:
        for src in sorted(by_source):
            ranked = sorted(by_source[src], key=source_rank_key)
            for k in ranked[:quota]:
                selected_keys.add(k)

    if len(selected_keys) < max_total:
        for k in sorted(meta, key=global_rank_key):
            if k in selected_keys:
                continue
            selected_keys.add(k)
            if len(selected_keys) >= max_total:
                break

    ordered = sorted(selected_keys, key=global_rank_key)
    return [(k, groups[k]) for k in ordered]


# ---------- YouTube audio preview excerpt ----------
def _is_usable_audio_file(path: Path) -> bool:
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    if not suffix or suffix in _NON_AUDIO_SUFFIXES:
        return False
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _find_cached_excerpt(cache_dir: Path, youtube_id: str) -> Path | None:
    if not cache_dir.exists():
        return None
    expected_stem = f"yt_{youtube_id}"
    for candidate in sorted(cache_dir.glob(f"{expected_stem}.*")):
        if candidate.stem == expected_stem and _is_usable_audio_file(candidate):
            return candidate
    return None


def _ytdlp_command_prefix() -> list[str] | None:
    if importlib.util.find_spec("yt_dlp") is not None:  # the engine's own copy, kept current with it
        return [sys.executable, "-m", "yt_dlp"]
    exe = shutil.which("yt-dlp")
    return [exe] if exe else None


def _should_retry_without_sections(stderr: str, returncode: int) -> bool:
    if returncode == 0:
        return True  # exited cleanly without output (e.g. track shorter than start_s)
    lower = (stderr or "").lower()
    return any(marker in lower for marker in _SECTION_FALLBACK_MARKERS)


def youtube_preview_excerpt(
    youtube_id: str,
    cache_dir: Path,
    *,
    duration_s: int = 35,
    start_s: int = 30,
    timeout: int = 45,
) -> Path | None:
    """Fetch and cache a short best-audio excerpt for a YouTube video via `yt-dlp`.

    Returns the cached audio `Path`, or `None` when `yt-dlp` is unavailable or fails.
    """
    if not youtube_id or not _YOUTUBE_ID_RE.fullmatch(youtube_id):
        return None
    if duration_s <= 0 or start_s < 0 or timeout <= 0:
        return None

    cache_path = Path(cache_dir)
    cached = _find_cached_excerpt(cache_path, youtube_id)
    if cached is not None:
        return cached

    cmd_prefix = _ytdlp_command_prefix()
    if cmd_prefix is None:
        return None

    try:
        cache_path.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.warning("could not create preview cache dir %s: %s", cache_path, e)
        return None

    url = f"https://www.youtube.com/watch?v={youtube_id}"
    try:
        with tempfile.TemporaryDirectory(prefix=f"yt_{youtube_id}_", dir=cache_path) as tmp_str:
            tmp_dir = Path(tmp_str)
            out_tmpl = str(tmp_dir / f"yt_{youtube_id}.%(ext)s")
            base_args = [
                *cmd_prefix,
                "--no-playlist",
                "--quiet",
                "--no-warnings",
                "-f", "bestaudio/best",
                "-o", out_tmpl,
            ]
            section_args = [
                *base_args,
                "--download-sections", f"*{start_s}-{start_s + duration_s}",
                "--", url,
            ]

            res = subprocess.run(section_args, capture_output=True, text=True, timeout=timeout, check=False)
            downloaded = _find_cached_excerpt(tmp_dir, youtube_id)

            if (res.returncode != 0 or downloaded is None) and _should_retry_without_sections(res.stderr, res.returncode):
                for leftover in tmp_dir.iterdir():
                    if leftover.is_file():
                        leftover.unlink(missing_ok=True)
                fallback_args = [*base_args, "--max-filesize", "15M", "--", url]
                res = subprocess.run(fallback_args, capture_output=True, text=True, timeout=timeout, check=False)
                downloaded = _find_cached_excerpt(tmp_dir, youtube_id)

            if res.returncode != 0 or downloaded is None:
                log.warning("yt-dlp failed for %s (rc=%s): %s", youtube_id, res.returncode, (res.stderr or "").strip()[:200])
                return None

            target = cache_path / f"yt_{youtube_id}{downloaded.suffix.lower()}"
            try:
                downloaded.replace(target)
                return target
            except OSError:
                # Concurrent worker may have populated the same cache file on Windows.
                if _is_usable_audio_file(target):
                    return target
                raise
    except subprocess.TimeoutExpired:
        log.warning("yt-dlp timed out after %ss for %s", timeout, youtube_id)
        return None
    except Exception as e:  # noqa: BLE001
        log.warning("yt-dlp excerpt failed for %s: %s", youtube_id, e)
        return None


# ---------- cosine.club unpreviewed fallback scorer ----------
def cosine_fallback_score(cosine_score: float | None, n_sources: int) -> dict | None:
    """Convert a server-side cosine.club similarity score + source count into a conservative
    score dict compatible with `recommend.score`, slightly discounted vs audio-verified tracks.
    """
    if cosine_score is None:
        return None
    try:
        raw = float(cosine_score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(raw):
        return None

    sound = min(max((raw - COSINE_FALLBACK_LO) / (COSINE_FALLBACK_HI - COSINE_FALLBACK_LO), 0.0), 1.0)
    agreement = min(max((n_sources - 1) / 2.0, 0.0), 1.0)
    combined = (COSINE_SOUND_WEIGHT * sound + COSINE_AGREEMENT_WEIGHT * agreement) * COSINE_FALLBACK_DISCOUNT
    score_val = min(max(combined, 0.0), 1.0)
    return {
        "score": round(score_val, 4),
        "sound": round(sound, 4),
        "tempo": None,
        "key": None,
        "agreement": round(agreement, 4),
    }


# ---------- lazy metadata merge & Spotify URI resolution ----------
def candidate_to_track_dict(cands: list[Candidate]) -> dict[str, Any]:
    """Merge metadata across candidate proposals for one song without querying Spotify."""
    if not cands:
        raise ValueError("cands must not be empty")

    base = next((c for c in cands if c.spotify_uri), cands[0])
    d: dict[str, Any] = {
        "artist": base.artist,
        "title": base.title,
        "spotify_uri": base.spotify_uri,
        "youtube_id": base.youtube_id,
        "cosine_id": base.cosine_id,
        "preview_url": base.preview_url,
        "duration_ms": base.duration_ms,
        "bpm": base.bpm,
        "key": base.key,
        "image_url": base.image_url,
        "album": base.album,
    }
    for c in cands:
        for field_name in (
            "artist", "title", "spotify_uri", "youtube_id", "cosine_id",
            "preview_url", "duration_ms", "bpm", "key", "image_url", "album",
        ):
            if not d[field_name]:
                val = getattr(c, field_name)
                if val:
                    d[field_name] = val
    return d


def resolve_spotify_uri(
    artist: str,
    title: str,
    search_fn: Callable[[str, str], list[dict[str, Any]]],
    matcher_fn: Callable[[str, str, str, str], bool | float] = same_song,
) -> dict[str, Any] | None:
    """Lazily search Spotify for a track and return the best matching hit, or None on miss/error."""
    if not (title or "").strip():
        return None
    try:
        hits = search_fn(artist, title) or []
    except Exception as e:  # noqa: BLE001
        log.warning("spotify search failed for %s - %s: %s", artist, title, e)
        return None

    best_hit: dict[str, Any] | None = None
    best_score = 0.0
    for hit in hits:
        if not isinstance(hit, dict) or not hit.get("spotify_uri"):
            continue
        try:
            res = matcher_fn(artist, title, hit.get("artist") or "", hit.get("title") or "")
        except Exception as e:  # noqa: BLE001
            log.warning("spotify matcher failed for %s - %s: %s", artist, title, e)
            continue
        if isinstance(res, bool):
            match_score = 1.0 if res else 0.0
        elif isinstance(res, (int, float)) and math.isfinite(res):
            match_score = float(res)
        else:
            match_score = 0.0
        if match_score > best_score:
            best_score = match_score
            best_hit = hit
    return best_hit
