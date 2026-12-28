from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from grooveyard import discovery, spotify
from grooveyard.music import same_song
from grooveyard.sources import Candidate, CosineClub, Seed


def _unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    return v / np.linalg.norm(v)


def _cluster_vecs(center: np.ndarray, count: int, seed: int, noise: float = 0.04) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        v = center + noise * rng.normal(size=center.shape).astype(np.float32)
        out.append(_unit(v))
    return out


# ---------- sources.py: Candidate.cosine_score & CosineClub ----------
def test_candidate_cosine_score_field_and_cosine_club_population(monkeypatch):
    c_default = Candidate("Artist", "Track", "spotify-radio")
    assert c_default.cosine_score is None
    assert c_default.extra == {}

    monkeypatch.setenv("COSINE_CLUB_API_KEY", "test-key")

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": {
                    "results": [
                        {
                            "query": "Sister Sledge - Lost In Music",
                            "track": {"artist": "Sister Sledge", "track": "Lost In Music"},
                            "similar_tracks": [
                                {
                                    "artist": "Linda Clifford",
                                    "track": "Runaway Love",
                                    "video_id": "abc123XYZ01",
                                    "id": "cos-42",
                                    "score": 0.912,
                                },
                                {
                                    "artist": "THP Orchestra",
                                    "track": "Two Hot For Love",
                                    "video_id": "def456UVW02",
                                    "id": "cos-43",
                                    "score": None,
                                },
                            ],
                        }
                    ]
                }
            }

    from grooveyard import sources

    monkeypatch.setattr(sources._http, "post", lambda *a, **kw: FakeResp())
    cands = CosineClub().for_crate({}, [Seed(1, "Sister Sledge", "Lost In Music")])
    assert len(cands) == 2
    assert cands[0].cosine_score == pytest.approx(0.912)
    assert cands[0].extra["cosine_score"] == pytest.approx(0.912)
    assert cands[0].youtube_id == "abc123XYZ01"
    assert cands[0].cosine_id == "cos-42"
    assert cands[1].cosine_score is None
    assert cands[1].extra["cosine_score"] is None


# ---------- pick_medoid_seeds ----------
def test_pick_medoid_seeds_avoids_extreme_outliers_in_two_clusters():
    dim = 64
    c1_center = np.zeros(dim, dtype=np.float32)
    c1_center[0] = 1.0
    c2_center = np.zeros(dim, dtype=np.float32)
    c2_center[1] = 1.0

    # Extreme outliers: anti-correlated with the two dense clusters (cosine distance ~ 2.0)
    outlier1 = -c1_center
    outlier2 = -c2_center

    c1_ids = list(range(1, 11))
    c2_ids = list(range(11, 21))
    outlier_ids = [101, 102]

    vecs: dict[int, np.ndarray] = {}
    for tid, v in zip(c1_ids, _cluster_vecs(c1_center, 10, seed=1)):
        vecs[tid] = v
    for tid, v in zip(c2_ids, _cluster_vecs(c2_center, 10, seed=2)):
        vecs[tid] = v
    vecs[101] = outlier1
    vecs[102] = outlier2

    track_ids = outlier_ids + c1_ids + c2_ids
    chosen = discovery.pick_medoid_seeds(track_ids, vecs, n=2)

    assert len(chosen) == 2
    assert set(chosen).isdisjoint(outlier_ids)
    assert any(t in c1_ids for t in chosen)
    assert any(t in c2_ids for t in chosen)


def test_pick_medoid_seeds_avoids_orthogonal_outliers_across_three_clusters():
    dim = 64
    centers = []
    for axis in range(3):
        c = np.zeros(dim, dtype=np.float32)
        c[axis] = 1.0
        centers.append(c)

    clusters = [list(range(1 + 10 * i, 11 + 10 * i)) for i in range(3)]
    outliers = [201, 202]
    vecs: dict[int, np.ndarray] = {}
    for idx, (ids, center) in enumerate(zip(clusters, centers)):
        for tid, v in zip(ids, _cluster_vecs(center, 10, seed=10 + idx)):
            vecs[tid] = v
    for i, oid in enumerate(outliers):
        o = np.zeros(dim, dtype=np.float32)
        o[10 + i] = 1.0
        vecs[oid] = o

    all_ids = clusters[0] + [201] + clusters[1] + [202] + clusters[2]
    chosen = discovery.pick_medoid_seeds(all_ids, vecs, n=3)

    assert len(chosen) == 3
    assert set(chosen).isdisjoint(outliers)
    for cluster in clusters:
        assert sum(1 for t in chosen if t in cluster) == 1


def test_pick_medoid_seeds_handles_fewer_embeddings_and_missing_vectors():
    dim = 16
    rng = np.random.default_rng(7)
    vecs = {
        1: _unit(rng.normal(size=dim)),
        2: _unit(rng.normal(size=dim)),
        3: np.zeros(dim, dtype=np.float32),  # zero vector -> treated as unembedded
    }
    track_ids = [1, 2, 3, 4, 5, 6, 7]

    chosen_a = discovery.pick_medoid_seeds(track_ids, vecs, n=5)
    chosen_b = discovery.pick_medoid_seeds(track_ids, vecs, n=5)

    assert chosen_a == chosen_b
    assert len(chosen_a) == 5
    assert len(set(chosen_a)) == 5
    # All validly embedded tracks must be included first
    assert chosen_a[:2] == [1, 2]
    assert set(chosen_a[2:]).issubset({3, 4, 5, 6, 7})

    # When total tracks <= n, returns all unique tracks
    assert len(discovery.pick_medoid_seeds([1, 2, 2, 4], vecs, n=8)) == 3
    # Edge cases: empty / non-positive n
    assert discovery.pick_medoid_seeds([], vecs, n=4) == []
    assert discovery.pick_medoid_seeds(track_ids, vecs, n=0) == []


def test_pick_medoid_seeds_is_deterministic_and_voronoi_fallback_works():
    dim = 32
    rng = np.random.default_rng(42)
    track_ids = list(range(1, 31))
    vecs = {tid: _unit(rng.normal(size=dim)) for tid in track_ids}

    first = discovery.pick_medoid_seeds(track_ids, vecs, n=5)
    second = discovery.pick_medoid_seeds(track_ids, vecs, n=5)
    assert first == second
    assert len(first) == 5
    assert len(set(first)) == 5

    # Verify the Voronoi refinement path directly too
    V = np.stack([vecs[t] for t in track_ids])
    D = np.clip(1.0 - (V @ V.T), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    init = discovery._pam_build(D, 5)
    refined = discovery._voronoi_refine(D, init)
    assert len(refined) == 5
    assert len(set(refined)) == 5

    # Edge cases: n=1 (global medoid), unnormalized vectors, and identical vectors
    single = discovery.pick_medoid_seeds(track_ids, {t: vecs[t] * 17.5 for t in track_ids}, n=1)
    assert len(single) == 1 and single[0] in track_ids
    same_v = _unit(np.ones(dim, dtype=np.float32))
    ident = discovery.pick_medoid_seeds([10, 20, 30, 40, 50], {t: same_v for t in [10, 20, 30, 40, 50]}, n=3)
    assert len(ident) == 3 and len(set(ident)) == 3


# ---------- select_candidates_with_quotas ----------
def test_select_candidates_with_quotas_protects_cosine_digging_source():
    groups: dict[str, list[Candidate]] = {}

    # 200 mainstream 2-source candidates (spotify-radio + ytmusic-radio)
    for i in range(200):
        key = f"mainstream|track {i:03d}"
        groups[key] = [
            Candidate("Mainstream", f"Track {i:03d}", "spotify-radio", spotify_uri=f"spotify:track:{i:022d}"),
            Candidate("Mainstream", f"Track {i:03d}", "ytmusic-radio", youtube_id=f"yt_{i:08d}"),
        ]

    # 30 single-source cosine.club digging candidates with distinct scores 0.60 .. 0.89
    for i in range(30):
        key = f"dig|gem {i:02d}"
        groups[key] = [
            Candidate("Dig", f"Gem {i:02d}", "cosine.club", cosine_id=f"c{i}", cosine_score=0.60 + 0.01 * i),
        ]

    selected = discovery.select_candidates_with_quotas(groups, max_total=100, min_per_source=25)
    assert len(selected) == 100

    keys = [k for k, _ in selected]
    assert len(keys) == len(set(keys))  # deduplicated

    cosine_selected = [k for k, cands in selected if any(c.source == "cosine.club" for c in cands)]
    assert len(cosine_selected) >= 25
    # Verify the top 25 highest-scoring cosine.club gems (indices 5..29) survived
    expected_top_gems = {f"dig|gem {i:02d}" for i in range(5, 30)}
    assert expected_top_gems.issubset(set(cosine_selected))

    # Remaining 75 slots should come from the 2-source mainstream pool
    mainstream_selected = [k for k in keys if k.startswith("mainstream|")]
    assert len(mainstream_selected) == 75


def test_select_candidates_with_quotas_edge_cases():
    # Empty and zero cap
    assert discovery.select_candidates_with_quotas({}, max_total=100, min_per_source=25) == []
    assert discovery.select_candidates_with_quotas({"a|b": []}, max_total=100, min_per_source=25) == []
    one_group = {"a|b": [Candidate("A", "B", "last.fm")]}
    assert discovery.select_candidates_with_quotas(one_group, max_total=0, min_per_source=5) == []

    # Single source
    single_src = {
        f"a|t{i}": [Candidate("A", f"t{i}", "last.fm")] * (i + 1)
        for i in range(15)
    }
    res_single = discovery.select_candidates_with_quotas(single_src, max_total=10, min_per_source=25)
    assert len(res_single) == 10
    # Higher occurrence count ranks first
    assert res_single[0][0] == "a|t14"

    # Many sources where num_sources * min_per_source > max_total (5 * 25 = 125 > 50 -> quota = 10 each)
    multi_src: dict[str, list[Candidate]] = {}
    src_names = ["s1", "s2", "s3", "s4", "s5"]
    for s in src_names:
        for i in range(30):
            multi_src[f"{s}|track {i:02d}"] = [Candidate(s, f"Track {i:02d}", s)]

    res_multi = discovery.select_candidates_with_quotas(multi_src, max_total=50, min_per_source=25)
    assert len(res_multi) == 50
    for s in src_names:
        count_s = sum(1 for _, cands in res_multi if any(c.source == s for c in cands))
        assert count_s >= 10

    # More sources than max_total: still caps cleanly at max_total
    res_tiny = discovery.select_candidates_with_quotas(multi_src, max_total=3, min_per_source=10)
    assert len(res_tiny) == 3

    # Backward-compatible cosine_score in extra dict still respected
    extra_groups = {
        "x|low": [Candidate("X", "Low", "cosine.club", extra={"cosine_score": 0.61})],
        "x|high": [Candidate("X", "High", "cosine.club", extra={"cosine_score": 0.94})],
    }
    res_extra = discovery.select_candidates_with_quotas(extra_groups, max_total=1, min_per_source=1)
    assert res_extra[0][0] == "x|high"


# ---------- youtube_preview_excerpt ----------
def test_youtube_preview_excerpt_cache_hit_and_ignores_incomplete(tmp_path, monkeypatch):
    # Should never invoke yt-dlp on cache hit
    monkeypatch.setattr(shutil, "which", lambda _name: (_ for _ in ()).throw(AssertionError("should not check yt-dlp")))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))

    cached = tmp_path / "yt_abc123XYZ01.m4a"
    cached.write_bytes(b"fake-audio-bytes")
    assert discovery.youtube_preview_excerpt("abc123XYZ01", tmp_path) == cached

    # Empty or .part files must NOT count as cache hits
    empty_dir = tmp_path / "empty_test"
    empty_dir.mkdir()
    (empty_dir / "yt_vid00000001.m4a").write_bytes(b"")
    (empty_dir / "yt_vid00000001.m4a.part").write_bytes(b"partial")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert discovery.youtube_preview_excerpt("vid00000001", empty_dir) is None


def test_youtube_preview_excerpt_missing_ytdlp_and_invalid_id(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    assert discovery.youtube_preview_excerpt("dQw4w9WgXcQ", tmp_path) is None
    assert discovery.youtube_preview_excerpt("../escape", tmp_path) is None
    assert discovery.youtube_preview_excerpt("", tmp_path) is None


def test_youtube_preview_excerpt_mocked_success_and_section_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/yt-dlp" if name == "yt-dlp" else None)

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        assert kwargs.get("shell") is not True
        calls.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx].replace("%(ext)s", "opus"))
        out_path.write_bytes(b"OggS-fake-opus-excerpt")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    res = discovery.youtube_preview_excerpt("vid12345678", tmp_path, duration_s=35, start_s=30, timeout=20)
    assert res == tmp_path / "yt_vid12345678.opus"
    assert res.exists() and res.read_bytes() == b"OggS-fake-opus-excerpt"
    assert len(calls) == 1
    assert "--download-sections" in calls[0]
    assert "*30-65" in calls[0]
    assert "--no-playlist" in calls[0]
    assert "--quiet" in calls[0]
    assert "https://www.youtube.com/watch?v=vid12345678" in calls[0]
    # No leftover temporary directories in cache_dir
    assert [p.name for p in tmp_path.iterdir()] == ["yt_vid12345678.opus"]

    # Second call uses cache without spawning subprocess
    assert discovery.youtube_preview_excerpt("vid12345678", tmp_path) == res
    assert len(calls) == 1

    # Fallback when --download-sections fails because ffmpeg is unavailable
    fallback_calls: list[list[str]] = []

    def fake_run_fallback(cmd, **kwargs):
        fallback_calls.append(list(cmd))
        if "--download-sections" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: ffmpeg not found for --download-sections")
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx].replace("%(ext)s", "m4a"))
        out_path.write_bytes(b"full-audio-fallback")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_fallback)
    res2 = discovery.youtube_preview_excerpt("vid87654321", tmp_path)
    assert res2 == tmp_path / "yt_vid87654321.m4a"
    assert len(fallback_calls) == 2
    assert "--download-sections" in fallback_calls[0]
    assert "--download-sections" not in fallback_calls[1]

    # Leading-hyphen YouTube ID and python -m yt_dlp module fallback
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "yt_dlp" else None)
    mod_calls: list[list[str]] = []

    def fake_mod_run(cmd, **kwargs):
        mod_calls.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx].replace("%(ext)s", "webm"))
        out_path.write_bytes(b"webm-bytes")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_mod_run)
    res3 = discovery.youtube_preview_excerpt("-tJYN-eG1zk", tmp_path)
    assert res3 == tmp_path / "yt_-tJYN-eG1zk.webm"
    assert mod_calls[0][1:3] == ["-m", "yt_dlp"]
    assert mod_calls[0][-2:] == ["--", "https://www.youtube.com/watch?v=-tJYN-eG1zk"]


def test_youtube_preview_excerpt_mocked_failure_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/yt-dlp" if name == "yt-dlp" else None)

    # Non-zero failure (unrelated to ffmpeg/sections -> fails cleanly without retry)
    fail_calls = 0

    def fake_fail(cmd, **kwargs):
        nonlocal fail_calls
        fail_calls += 1
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Video unavailable")

    monkeypatch.setattr(subprocess, "run", fake_fail)
    assert discovery.youtube_preview_excerpt("badVid12345", tmp_path) is None
    assert fail_calls == 1
    assert list(tmp_path.iterdir()) == []

    # Timeout -> returns None without raising or leaking temp files
    def fake_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1))

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    assert discovery.youtube_preview_excerpt("slowVid1234", tmp_path, timeout=5) is None
    assert list(tmp_path.iterdir()) == []


# ---------- cosine_fallback_score ----------
def test_cosine_fallback_score_monotonic_clamped_and_conservative():
    assert discovery.cosine_fallback_score(None, 1) is None
    assert discovery.cosine_fallback_score(math.nan, 1) is None
    assert discovery.cosine_fallback_score(math.inf, 1) is None

    scores = [discovery.cosine_fallback_score(s, 1) for s in (0.5, 0.65, 0.8, 0.92, 1.0)]
    for sc in scores:
        assert sc is not None
        assert set(sc.keys()) == {"score", "sound", "tempo", "key", "agreement"}
        assert sc["tempo"] is None and sc["key"] is None
        assert 0.0 <= sc["score"] <= 1.0
        assert 0.0 <= sc["sound"] <= 1.0
        assert 0.0 <= sc["agreement"] <= 1.0

    # Strictly increasing across [0.5, 1.0]
    for a, b in zip(scores, scores[1:]):
        assert a["sound"] < b["sound"]
        assert a["score"] < b["score"]

    # Source agreement increases score monotonically across 1 -> 2 -> 3 sources
    s1 = discovery.cosine_fallback_score(0.85, 1)
    s2 = discovery.cosine_fallback_score(0.85, 2)
    s3 = discovery.cosine_fallback_score(0.85, 3)
    assert s1["score"] < s2["score"] < s3["score"]
    assert s1["agreement"] == 0.0 and s2["agreement"] == 0.5 and s3["agreement"] == 1.0

    # Clamping on out-of-range inputs
    low = discovery.cosine_fallback_score(-3.0, 0)
    high = discovery.cosine_fallback_score(5.0, 99)
    assert low["sound"] == 0.0 and low["agreement"] == 0.0 and low["score"] == 0.0
    assert high["sound"] == 1.0 and high["agreement"] == 1.0 and 0.0 < high["score"] < 1.0

    # Strictly discounted below audio-verified recommend.score (sound*0.6 + 0.125 + agreement*0.15)
    for raw_cos in (0.5, 0.75, 0.9, 1.0):
        for n_src in (1, 2, 3):
            fb = discovery.cosine_fallback_score(raw_cos, n_src)
            verified_equiv = 0.6 * fb["sound"] + 0.15 * 0.5 + 0.10 * 0.5 + 0.15 * fb["agreement"]
            assert fb["score"] < verified_equiv


# ---------- candidate_to_track_dict & resolve_spotify_uri ----------
def test_candidate_to_track_dict_merges_without_calling_spotify(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("spotify.search must not be called by candidate_to_track_dict")

    monkeypatch.setattr(spotify, "search", boom)

    # Non-Spotify candidates only
    cands_no_sp = [
        Candidate(
            artist="Linda Clifford", title="Runaway Love", source="cosine.club",
            youtube_id="yt_linda", cosine_id="cos_linda", cosine_score=0.91,
        ),
        Candidate(
            artist="Linda Clifford", title="Runaway Love", source="ytmusic-radio",
            youtube_id="yt_other", album="If My Friends Could See Me Now",
            duration_ms=420000, image_url="https://img/cover.jpg",
        ),
    ]
    d1 = discovery.candidate_to_track_dict(cands_no_sp)
    assert d1["artist"] == "Linda Clifford"
    assert d1["title"] == "Runaway Love"
    assert d1["spotify_uri"] is None
    assert d1["youtube_id"] == "yt_linda"
    assert d1["cosine_id"] == "cos_linda"
    assert d1["album"] == "If My Friends Could See Me Now"
    assert d1["duration_ms"] == 420000
    assert d1["image_url"] == "https://img/cover.jpg"

    # Mixed candidates with Spotify metadata present: prefers Spotify candidate as base
    cands_with_sp = [
        Candidate(
            artist="Daft Punk", title="Digital Love", source="cosine.club",
            youtube_id="yt_dp", cosine_id="cos_dp", bpm=124.5,
        ),
        Candidate(
            artist="Daft Punk", title="Digital Love", source="spotify-radio",
            spotify_uri="spotify:track:2VEZx7NWsZ1D0eJ4uv5Fym",
            preview_url="https://p.scdn.co/preview.mp3",
            key="9B", album="Discovery", duration_ms=298000,
            image_url="https://i.scdn.co/img.jpg",
        ),
    ]
    d2 = discovery.candidate_to_track_dict(cands_with_sp)
    assert d2["spotify_uri"] == "spotify:track:2VEZx7NWsZ1D0eJ4uv5Fym"
    assert d2["preview_url"] == "https://p.scdn.co/preview.mp3"
    assert d2["youtube_id"] == "yt_dp"
    assert d2["cosine_id"] == "cos_dp"
    assert d2["bpm"] == 124.5
    assert d2["key"] == "9B"
    assert d2["album"] == "Discovery"
    assert d2["duration_ms"] == 298000
    assert d2["image_url"] == "https://i.scdn.co/img.jpg"

    with pytest.raises(ValueError):
        discovery.candidate_to_track_dict([])


def test_resolve_spotify_uri_matches_and_handles_errors():
    hits = [
        {"artist": "Wrong Artist", "title": "Runaway Love", "spotify_uri": "spotify:track:wrong"},
        {"artist": "Linda Clifford", "title": "Runaway Love", "spotify_uri": None},  # missing URI
        {"artist": "Linda Clifford", "title": "Runaway Love - 12\" Version", "spotify_uri": "spotify:track:right1"},
        {"artist": "Linda Clifford", "title": "Runaway Love", "spotify_uri": "spotify:track:right2"},
    ]

    # Boolean matcher (same_song): picks first valid matching hit
    hit = discovery.resolve_spotify_uri("Linda Clifford", "Runaway Love", lambda a, t: hits, same_song)
    assert hit is not None
    assert hit["spotify_uri"] == "spotify:track:right1"

    # Numeric score matcher: picks highest-scoring match
    def score_matcher(a, t, ha, ht):
        if not same_song(a, t, ha, ht):
            return 0.0
        return 1.0 if ht == t else 0.7

    best = discovery.resolve_spotify_uri("Linda Clifford", "Runaway Love", lambda a, t: hits, score_matcher)
    assert best is not None
    assert best["spotify_uri"] == "spotify:track:right2"

    # No match
    assert discovery.resolve_spotify_uri("Unknown", "Nonexistent", lambda a, t: hits, same_song) is None
    assert discovery.resolve_spotify_uri("Artist", "", lambda a, t: hits, same_song) is None

    # Exception in search_fn (e.g. SpotAPI outage) returns None without raising
    def failing_search(a, t):
        raise ConnectionError("SpotAPI unreachable")

    assert discovery.resolve_spotify_uri("Linda Clifford", "Runaway Love", failing_search, same_song) is None

    # Exception in matcher_fn does not crash
    def failing_matcher(a, t, ha, ht):
        raise RuntimeError("matcher bug")

    assert discovery.resolve_spotify_uri("Linda Clifford", "Runaway Love", lambda a, t: hits, failing_matcher) is None


# ---------- Wave 3 integration: recommend(), crates.decide/push_pending(), api.track_audio() ----------
def _insert_owned_analysed(cid: int | None, title: str, artist: str, vec: np.ndarray, *, bpm: float = 124.0, key: str = "8A") -> int:
    from grooveyard import db

    tid = db.upsert_track(
        {"title": title, "artist": artist, "file_path": f"C:\\music\\{artist} - {title}.mp3", "bpm": bpm, "key": key}
    )
    db.connect().execute(
        "INSERT OR REPLACE INTO analysis (track_id, embedding, emb_source, bpm_est, key_est, analysed_at)"
        " VALUES (?, ?, 'file', ?, ?, 0)",
        (tid, vec.astype(np.float32).tobytes(), bpm, key),
    )
    if cid is not None:
        db.connect().execute(
            "INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)",
            (cid, tid),
        )
    return tid


def test_recommend_uses_kmedoids_quotas_lazy_spotify_youtube_excerpt_and_cosine_fallback(monkeypatch):
    import json

    from grooveyard import audio, config, crates, db, recommend
    from grooveyard.sources import Source

    dim = 1280
    c1 = np.zeros(dim, dtype=np.float32)
    c1[0] = 1.0
    c2 = np.zeros(dim, dtype=np.float32)
    c2[1] = 1.0

    cid = crates.create("Digging Crate")
    c1_titles = []
    c2_titles = []
    for i, v in enumerate(_cluster_vecs(c1, 6, seed=101)):
        t = f"ClusterA {i}"
        _insert_owned_analysed(cid, t, f"ArtA{i}", v)
        c1_titles.append(f"ArtA{i} - {t}")
    for i, v in enumerate(_cluster_vecs(c2, 6, seed=202)):
        t = f"ClusterB {i}"
        _insert_owned_analysed(cid, t, f"ArtB{i}", v)
        c2_titles.append(f"ArtB{i} - {t}")

    # Two extreme anti-correlated outliers in the crate that farthest-point would pick
    outlier_titles = []
    for idx, vec in enumerate((-c1, -c2)):
        t = f"Outlier {idx}"
        _insert_owned_analysed(cid, t, f"OutArt{idx}", vec)
        outlier_titles.append(f"OutArt{idx} - {t}")

    # Pre-populate a cached YouTube excerpt for one digging track
    yt_excerpt = config.cache_dir("previews") / "yt_ytCached999.opus"
    yt_excerpt.write_bytes(b"OggS-cached-youtube-audio")

    # Never allow spotify.search() or Deezer HTTP calls during recommend()
    monkeypatch.setattr(
        spotify,
        "search",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("spotify.search must not be called in recommend()")),
    )
    monkeypatch.setattr(recommend, "_deezer_preview", lambda *a, **kw: None)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(recommend, "MAX_SEEDS", 2)
    monkeypatch.setattr(recommend, "MAX_CANDIDATES", 100)

    analysed_paths: list[str] = []

    def fake_analyse(path, *, is_preview, duration_s=None, need_tempo_key=True):
        analysed_paths.append(str(path))
        return {"embedding": c1.copy(), "descriptors": {"energy": 0.7}, "bpm_est": 124.0, "key_est": "8A"}

    monkeypatch.setattr(audio, "preview_file", lambda url: Path(f"fake_{abs(hash(url))}.mp3"))
    monkeypatch.setattr(audio, "analyse", fake_analyse)

    # 180 mainstream 2-source candidates + 30 single-source cosine.club gems + 1 unpreviewable last.fm track
    class FakeSpotifyRadio(Source):
        name = "spotify-radio"

        def for_crate(self, crate, seeds):
            return [
                Candidate(
                    f"MainArt{i}", f"MainTrack {i:03d}", self.name,
                    spotify_uri=f"spotify:track:main{i:018d}",
                    preview_url=f"https://preview.example/main_{i}.mp3",
                )
                for i in range(180)
            ]

    class FakeYTMusic(Source):
        name = "ytmusic-radio"

        def for_crate(self, crate, seeds):
            return [
                Candidate(f"MainArt{i}", f"MainTrack {i:03d}", self.name, youtube_id=f"ytMain{i:05d}")
                for i in range(180)
            ]

    class FakeCosine(Source):
        name = "cosine.club"

        def for_crate(self, crate, seeds):
            gems = [
                Candidate(
                    f"DigArt{i}", f"Gem {i:02d}", self.name,
                    cosine_id=f"cos_{i}",
                    youtube_id="ytCached999" if i == 29 else f"ytUnavail{i:02d}",
                    cosine_score=0.65 + 0.01 * i,
                )
                for i in range(30)
            ]
            return gems

    class FakeLastFm(Source):
        name = "last.fm"

        def for_crate(self, crate, seeds):
            return [Candidate("GhostArt", "NoPreviewNoCosine", self.name)]

    monkeypatch.setattr(
        recommend, "all_sources", lambda: [FakeSpotifyRadio(), FakeYTMusic(), FakeCosine(), FakeLastFm()]
    )

    res = recommend.recommend(cid)

    # 1) k-medoids seeds come from the 2 dense clusters, NOT the 2 outliers
    assert len(res["seeds"]) == 2
    assert set(res["seeds"]).isdisjoint(outlier_titles)
    assert any(s in c1_titles for s in res["seeds"])
    assert any(s in c2_titles for s in res["seeds"])

    recs = db.rows(
        "SELECT t.artist, t.title, t.spotify_uri, t.youtube_id, r.score, r.sound, r.tempo, r.key, r.crate_fit, r.sources"
        " FROM recommendations r JOIN tracks t ON t.id=r.track_id"
        " WHERE r.crate_id=? AND r.scope='outside'",
        (cid,),
    )
    cosine_recs = [r for r in recs if "cosine.club" in json.loads(r["sources"])]
    # 2) At least 25 cosine.club gems survived quota protection (all retained via YT excerpt or cosine fallback!)
    assert len(cosine_recs) >= 25
    assert all(r["spotify_uri"] is None for r in cosine_recs)

    # 3) Gem 29 used the cached YouTube excerpt and got audio-verified analysis
    assert str(yt_excerpt) in analysed_paths
    gem29 = next(r for r in cosine_recs if r["title"] == "Gem 29")
    gem29_analysis = db.one(
        "SELECT a.emb_source, a.embedding FROM analysis a JOIN tracks t ON t.id=a.track_id WHERE t.title='Gem 29'"
    )
    assert gem29_analysis["emb_source"] == "preview"
    assert gem29_analysis["embedding"] is not None

    # 4) Unpreviewed cosine.club gems were retained with conservative cosine_fallback_score
    gem28 = next(r for r in cosine_recs if r["title"] == "Gem 28")
    expected_fb = discovery.cosine_fallback_score(0.65 + 0.01 * 28, 1)
    assert gem28["score"] == pytest.approx(expected_fb["score"])
    assert gem28["crate_fit"] == pytest.approx(expected_fb["score"])
    assert gem28["tempo"] is None and gem28["key"] is None

    # 5) Unpreviewable non-cosine candidate was dropped cleanly
    assert not any(r["title"] == "NoPreviewNoCosine" for r in recs)

    # 6) Each rerun listens to candidates the cap left out before, and never duplicates a track row
    def outside_heard():
        n = db.one("SELECT COUNT(*) n, COUNT(DISTINCT version_key) v FROM tracks WHERE file_path IS NULL")
        assert n["n"] == n["v"]
        return n["n"]

    assert outside_heard() == 100
    recommend.recommend(cid)
    assert outside_heard() == 200
    recommend.recommend(cid)
    assert outside_heard() == 211  # every candidate the sources named
    recommend.recommend(cid)
    assert outside_heard() == 211


def test_analyse_track_falls_back_to_youtube_excerpt_when_deezer_errors(monkeypatch):
    from grooveyard import audio, config, db, recommend

    tid = db.upsert_track({"artist": "DigArtist", "title": "Rare Cut", "youtube_id": "rareYt12345"})
    yt_excerpt = config.cache_dir("previews") / "yt_rareYt12345.m4a"
    yt_excerpt.write_bytes(b"fake-m4a-bytes")

    monkeypatch.setattr(
        recommend, "_deezer_preview", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("deezer offline"))
    )
    seen = []

    def fake_analyse(path, *, is_preview, duration_s=None, need_tempo_key=True):
        seen.append((Path(path), is_preview, need_tempo_key))
        v = np.ones(1280, dtype=np.float32)
        v /= np.linalg.norm(v)
        return {"embedding": v, "descriptors": {"energy": 0.6}, "bpm_est": 122.0, "key_est": "9A"}

    monkeypatch.setattr(audio, "analyse", fake_analyse)

    assert recommend.analyse_track(tid) is True
    assert seen == [(yt_excerpt, True, True)]
    row = db.one("SELECT emb_source, error, bpm_est, key_est FROM analysis WHERE track_id=?", (tid,))
    assert row["emb_source"] == "preview" and row["error"] is None
    assert row["bpm_est"] == 122.0 and row["key_est"] == "9A"


def test_crates_decide_and_push_pending_lazy_spotify_resolution(monkeypatch):
    from grooveyard import crates, db

    with db.tx() as conn:
        conn.execute("INSERT INTO crates (name, created_at) VALUES ('Linked', 0)")
        conn.execute(
            "INSERT INTO crate_links (crate_id, kind, ref, name)"
            " VALUES (1, 'spotify', 'spotify:playlist:37i9dQZF1E8NE4OUwXuWlZ', 'Linked')"
        )
    cid = db.one("SELECT id FROM crates")["id"]

    # Non-Spotify recommendation (e.g. from cosine.club)
    tid_orig = db.upsert_track({"artist": "Linda Clifford", "title": "Runaway Love", "cosine_id": "cos-1"})

    # 1) Logged out: returns "login needed" WITHOUT calling spotify.search()
    monkeypatch.setattr(
        spotify,
        "search",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("spotify.search must not run when logged out")),
    )
    res_logged_out = crates.decide(cid, tid_orig, "keep")
    assert res_logged_out == {"ok": True, "pushed": "login needed"}
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_orig))["pushed"] == 0

    # 2) Logged in: lazy resolution prefers exact same_version over radio edit, updates track metadata, and pushes
    monkeypatch.setenv("SPOTIFY_COOKIE", "sp_dc=valid-cookie")
    pushed_batches: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(spotify, "add_to_playlist", lambda pl, uris: pushed_batches.append((pl, list(uris))))

    def fake_search(artist, title):
        if "Runaway Love" in title:
            return [
                {
                    "artist": "Linda Clifford",
                    "title": "Runaway Love - Radio Edit",
                    "spotify_uri": "spotify:track:radio11111111111111111",
                    "album": "Radio Single",
                    "image_url": "https://img/radio.jpg",
                    "preview_url": "https://p/radio.mp3",
                },
                {
                    "artist": "Linda Clifford",
                    "title": "Runaway Love",
                    "spotify_uri": "spotify:track:orig222222222222222222",
                    "album": "If My Friends Could See Me Now",
                    "image_url": "https://img/orig.jpg",
                    "preview_url": "https://p/orig.mp3",
                },
            ]
        if "Solomun Remix" in title:
            # Only original exists on Spotify -> must NOT wrongly push original for a remix!
            return [
                {
                    "artist": "Fisher",
                    "title": "Losing It",
                    "spotify_uri": "spotify:track:fisherorig000000000000",
                }
            ]
        if "Collision" in title:
            return [
                {
                    "artist": "DupArt",
                    "title": "Collision Track",
                    "spotify_uri": "spotify:track:alreadyowned0000000000",
                }
            ]
        if "Outage" in title:
            raise ConnectionError("SpotAPI down")
        return []

    monkeypatch.setattr(spotify, "search", fake_search)

    pushed_n = crates.push_pending(cid)
    assert pushed_n == 1
    assert pushed_batches == [("spotify:playlist:37i9dQZF1E8NE4OUwXuWlZ", ["spotify:track:orig222222222222222222"])]
    t_row = db.one("SELECT spotify_uri, album, image_url, preview_url FROM tracks WHERE id=?", (tid_orig,))
    assert t_row["spotify_uri"] == "spotify:track:orig222222222222222222"
    assert t_row["album"] == "If My Friends Could See Me Now"
    assert t_row["image_url"] == "https://img/orig.jpg"
    assert t_row["preview_url"] == "https://p/orig.mp3"
    ct_row = db.one("SELECT pushed, origin FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_orig))
    assert ct_row["pushed"] == 1 and ct_row["origin"] == "linked"

    # 3) Version-aware guard: remix does NOT match original on Spotify; stays safely kept locally (pushed=0)
    tid_remix = db.upsert_track({"artist": "Fisher", "title": "Losing It (Solomun Remix)", "cosine_id": "cos-rmx"})
    res_remix = crates.decide(cid, tid_remix, "keep")
    assert res_remix == {"ok": True, "pushed": 0}
    assert db.one("SELECT spotify_uri FROM tracks WHERE id=?", (tid_remix,))["spotify_uri"] is None
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_remix))["pushed"] == 0

    # 4) SpotAPI outage during search does NOT fail local keep
    tid_outage = db.upsert_track({"artist": "VinylArt", "title": "Outage Cut", "cosine_id": "cos-out"})
    res_outage = crates.decide(cid, tid_outage, "keep")
    assert res_outage == {"ok": True, "pushed": 0}
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_outage))["pushed"] == 0

    # 5) URI collision with another track row does NOT crash with IntegrityError; still pushes cleanly
    other_id = db.upsert_track(
        {"artist": "DupArt", "title": "Collision Track", "spotify_uri": "spotify:track:alreadyowned0000000000"}
    )
    tid_dup = db.upsert_track({"artist": "DupArt", "title": "Collision Track", "cosine_id": "cos-dup"})
    assert other_id != tid_dup
    pushed_batches.clear()
    res_dup = crates.decide(cid, tid_dup, "keep")
    assert res_dup == {"ok": True, "pushed": 1}
    assert pushed_batches == [("spotify:playlist:37i9dQZF1E8NE4OUwXuWlZ", ["spotify:track:alreadyowned0000000000"])]
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_dup))["pushed"] == 1
    # Unresolved tracks (remix + outage) remain pending (pushed=0)
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_remix))["pushed"] == 0
    assert db.one("SELECT pushed FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid_outage))["pushed"] == 0


def test_api_track_audio_youtube_excerpt_fallback_and_playable_flag(monkeypatch):
    import importlib

    from fastapi.testclient import TestClient

    from grooveyard import api, config, crates, db, recommend

    monkeypatch.setenv("GROOVEYARD_TOKEN", "")
    importlib.reload(api)
    client = TestClient(api.app)

    cid = crates.create("YouTube Playable")
    tid_cached = db.upsert_track({"artist": "YTArt", "title": "Cached Excerpt", "youtube_id": "apiVid12345"})
    tid_missing = db.upsert_track({"artist": "YTArt", "title": "Missing Excerpt", "youtube_id": "apiMiss1234"})
    crates.add_track(cid, tid_cached)
    crates.add_track(cid, tid_missing)

    crate_resp = client.get(f"/crates/{cid}")
    assert crate_resp.status_code == 200
    tracks_by_id = {t["id"]: t for t in crate_resp.json()["tracks"]}
    assert tracks_by_id[tid_cached]["playable"] is True

    monkeypatch.setattr(recommend, "_deezer_preview", lambda *a, **kw: None)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    excerpt = config.cache_dir("previews") / "yt_apiVid12345.opus"
    excerpt.write_bytes(b"OggS-api-audio-payload")

    r_ok = client.get(f"/tracks/{tid_cached}/audio")
    assert r_ok.status_code == 200
    assert r_ok.content == b"OggS-api-audio-payload"
    assert r_ok.headers["content-type"].startswith("audio/ogg")

    r_miss = client.get(f"/tracks/{tid_missing}/audio")
    assert r_miss.status_code == 404


# ---------- seeds move between runs ----------
def test_rotating_seeds_cover_the_crate_before_repeating():
    rng = np.random.default_rng(3)
    centres = np.eye(4, 32, dtype=np.float32)
    vecs = {i: centres[i % 4] + 0.05 * rng.standard_normal(32).astype(np.float32) for i in range(20)}
    ids = [*vecs, 100]  # 100 has no embedding
    used: dict[int, float] = {}
    runs = []
    for run in range(6):
        seeds = discovery.pick_rotating_seeds(ids, vecs, used, n=4)
        runs.append(seeds)
        used |= {t: float(run) for t in seeds}

    assert runs[0] == discovery.pick_medoid_seeds(ids, vecs, 4)
    assert all({t % 4 for t in r} == {0, 1, 2, 3} for r in runs[:5])  # every run spans the whole crate
    assert len({t for r in runs[:5] for t in r}) == 20
    assert runs[5][0] == 100 and set(runs[5][1:]) <= set(runs[0])  # then the leftover and the oldest


def test_recommend_asks_about_new_tracks_and_keeps_recent_ones(monkeypatch):
    from grooveyard import crates, db, recommend
    from grooveyard.sources import Source

    cid = crates.create("Big Crate")
    for i, v in enumerate(_cluster_vecs(np.eye(1, 1280, dtype=np.float32)[0], 6, seed=5)):
        _insert_owned_analysed(cid, f"Song {i}", f"Art{i}", v)
    asked: list[list[int]] = []

    class Fake(Source):
        name = "fake"

        def for_crate(self, crate, seeds):
            asked.append([s.track_id for s in seeds])
            return [Candidate("Someone", "Something", self.name)]

    monkeypatch.setattr(recommend, "MAX_SEEDS", 2)
    monkeypatch.setattr(recommend, "all_sources", lambda: [Fake()])
    monkeypatch.setattr(recommend, "_deezer_preview", lambda *a, **kw: None)

    recommend.recommend(cid)
    recommend.recommend(cid)
    assert len(asked[0]) == 2 and len(asked[1]) == 4
    assert set(asked[1][:2]).isdisjoint(asked[0]) and set(asked[1][2:]) == set(asked[0])

    # after the cached answers expire, old seeds no longer add requests to every run
    db.connect().execute("UPDATE crate_seeds SET used_at=0")
    recommend.recommend(cid)
    assert len(asked[2]) == 2 and set(asked[2]).isdisjoint(asked[1])
