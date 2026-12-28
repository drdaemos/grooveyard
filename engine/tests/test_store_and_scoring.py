import json
import sqlite3

import numpy as np
import pytest

from grooveyard import audio, crates, db, recommend


def _owned(title, artist="Artist", **kw):
    return db.upsert_track({"title": title, "artist": artist, "file_path": f"C:\\m\\{artist} - {title}.mp3", **kw})


def _vec(seed):
    v = np.random.default_rng(seed).normal(size=1280).astype(np.float32)
    return v / np.linalg.norm(v)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def _analysed(tid, vec, *, descriptors=None, bpm_est=None, key_est=None):
    db.connect().execute(
        "INSERT OR REPLACE INTO analysis (track_id, embedding, emb_source, bpm_est, key_est, descriptors, analysed_at)"
        " VALUES (?, ?, 'file', ?, ?, ?, 0)",
        (tid, vec.tobytes(), bpm_est, key_est, json.dumps(descriptors) if descriptors is not None else None),
    )


def test_upsert_merges_on_unique_ids_and_keeps_values():
    a = db.upsert_track({"spotify_uri": "spotify:track:1", "title": "Song", "artist": "X", "bpm": 120})
    b = db.upsert_track({"spotify_uri": "spotify:track:1", "title": "Song", "bpm": None, "key": "8A"})
    assert a == b
    t = db.one("SELECT * FROM tracks WHERE id=?", (a,))
    assert t["bpm"] == 120 and t["key"] == "8A" and t["song_key"] == "x|song"


def test_outside_track_folds_into_owned_song():
    owned = _owned("Lost In Music", "Sister Sledge")
    tid = crates.upsert_outside({"spotify_uri": "spotify:track:abc", "title": "Lost in Music - 1995 Remaster", "artist": "Sister Sledge"})
    assert tid == owned
    t = db.one("SELECT * FROM tracks WHERE id=?", (owned,))
    assert t["spotify_uri"] == "spotify:track:abc"
    assert db.one("SELECT COUNT(*) n FROM tracks")["n"] == 1


def test_keep_and_reject_without_spotify_link():
    cid = crates.create("Ramp Up")
    tid = db.upsert_track({"title": "Outside", "artist": "Y", "spotify_uri": "spotify:track:zzz"})
    assert crates.decide(cid, tid, "keep")["pushed"] == 0
    ct = db.one("SELECT * FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid))
    assert ct["origin"] == "kept" and ct["pushed"] == 1  # unlinked crate: nothing to push
    crates.decide(cid, tid, "reject")
    assert db.one("SELECT * FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid)) is None
    assert db.one("SELECT decision FROM decisions WHERE track_id=?", (tid,))["decision"] == "reject"


def test_keep_on_linked_crate_waits_for_login():
    with db.tx() as conn:
        conn.execute("INSERT INTO crates (name, created_at) VALUES ('L', 0)")
        conn.execute("INSERT INTO crate_links (crate_id, kind, ref, name) VALUES (1, 'spotify', 'spotify:playlist:37i9dQZF1E8NE4OUwXuWlZ', 'L')")
    cid = db.one("SELECT id FROM crates")["id"]
    tid = db.upsert_track({"title": "Outside", "artist": "Y", "spotify_uri": "spotify:track:zzz"})
    assert crates.decide(cid, tid, "keep")["pushed"] == "login needed"
    assert db.one("SELECT pushed FROM crate_tracks WHERE track_id=?", (tid,))["pushed"] == 0


def test_score_prefers_close_sound_tempo_and_key():
    base = _vec(1)
    crate_ids = []
    for i in range(4):
        v = _unit(base + 0.3 * _vec(10 + i))
        tid = _owned(f"crate {i}", bpm=124, key="8A")
        _analysed(tid, v)
        crate_ids.append(tid)
    for i in range(60):
        _analysed(_owned(f"noise {i}"), _vec(100 + i))

    near = _unit(base + 0.3 * _vec(99))
    far_vec = _vec(500)

    # Multi-track crate profile defaults to crate_fit (no Camelot key penalty, distribution tempo)
    p = recommend.profile(crate_ids)
    good = recommend.score(p, near, 124, "9A", 3)
    good_clash_key = recommend.score(p, near, 124, "2B", 3)
    off_tempo = recommend.score(p, near, 100, "3B", 1)
    far = recommend.score(p, far_vec, 124, "8A", 1)
    assert good["key"] is None
    assert good["score"] == good_clash_key["score"]
    assert good["score"] > off_tempo["score"] > far["score"]
    assert good["sound"] > 0.5 > far["sound"]
    assert good["agreement"] == 1.0
    assert recommend.score(p, near, None, None, None)["agreement"] is None

    # Single-track seed profile defaults to mix_next (rewards Camelot proximity + tight BPM)
    seed_p = recommend.profile([crate_ids[0]])
    mix_exact = recommend.score(seed_p, near, 124, "8A", 3)
    mix_adj = recommend.score(seed_p, near, 124, "9A", 3)
    mix_clash = recommend.score(seed_p, near, 124, "2B", 3)
    mix_off_bpm = recommend.score(seed_p, near, 100, "8A", 3)
    assert mix_exact["key"] == pytest.approx(1.0)
    assert mix_adj["key"] == pytest.approx(0.85)
    assert mix_clash["key"] < 0.05
    assert mix_exact["tempo"] == pytest.approx(1.0)
    assert mix_exact["score"] > mix_adj["score"] > mix_clash["score"]
    assert mix_exact["score"] > mix_off_bpm["score"]


def test_descriptors_persisted_in_analysis_and_migrated(tmp_path, monkeypatch):
    # Verify _migrate_schema adds descriptors column to legacy analysis table
    legacy_path = tmp_path / "legacy.db"
    raw_conn = sqlite3.connect(legacy_path)
    raw_conn.execute(
        "CREATE TABLE analysis (track_id INTEGER PRIMARY KEY, embedding BLOB, emb_source TEXT,"
        " bpm_est REAL, key_est TEXT, error TEXT, analysed_at REAL NOT NULL)"
    )
    raw_conn.commit()
    raw_conn.close()
    migrated = db.connect(legacy_path)
    cols = {r["name"] for r in migrated.execute("PRAGMA table_info(analysis)").fetchall()}
    assert "descriptors" in cols

    # Verify analyse_track persists descriptors JSON and _features loads it back
    tid = _owned("Peak Track", "DJ Test", bpm=126, key="9A")
    emb = _vec(7)
    desc = {"rms_db": -9.5, "energy": 0.8417, "crest_factor": 0.35, "brightness": 0.42, "flatness": 0.12, "onset_density": 0.71}
    monkeypatch.setattr(audio, "analyse", lambda *a, **kw: {"embedding": emb, "descriptors": desc, "bpm_est": 126.0, "key_est": "9A"})

    assert recommend.analyse_track(tid) is True
    row = db.one("SELECT descriptors FROM analysis WHERE track_id=?", (tid,))
    assert json.loads(row["descriptors"]) == desc
    feat = recommend._features([tid])[tid]
    assert feat["descriptors"] == desc


def test_contrastive_rejects_and_sibling_crates_influence_recommend(monkeypatch):
    from grooveyard.sources import Source

    rng = np.random.default_rng(17)

    def rdir():
        return _unit(rng.normal(size=1280))

    genre, d_a, d_b, d_rej = rdir(), rdir(), rdir(), rdir()
    c_a = _unit(0.88 * genre + 0.38 * d_a)
    c_b = _unit(0.88 * genre + 0.38 * d_b)
    c_rej = _unit(0.88 * genre + 0.32 * d_a + 0.36 * d_rej)

    cid_a = crates.create("Peak Crate")
    cid_b = crates.create("Late Night Crate")

    desc_a = {"energy": 0.88, "brightness": 0.70, "onset_density": 0.82}
    desc_b = {"energy": 0.30, "brightness": 0.25, "onset_density": 0.30}
    desc_rej = {"energy": 0.78, "brightness": 0.80, "onset_density": 0.72}

    # Crate A (8 tracks)
    for i in range(8):
        tid = _owned(f"peak {i}", artist=f"PeakArt{i}", bpm=126, key="8A")
        _analysed(tid, _unit(c_a + 0.16 * rdir()), descriptors=desc_a)
        db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid_a, tid))

    # Sibling Crate B (8 tracks)
    for i in range(8):
        tid = _owned(f"late {i}", artist=f"LateArt{i}", bpm=118, key="8A")
        _analysed(tid, _unit(c_b + 0.16 * rdir()), descriptors=desc_b)
        db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid_b, tid))

    # Explicitly rejected tracks for Crate A (4 tracks)
    for i in range(4):
        tid = _owned(f"bad {i}", artist=f"BadArt{i}", bpm=126, key="8A")
        _analysed(tid, _unit(c_rej + 0.10 * rdir()), descriptors=desc_rej)
        crates.decide(cid_a, tid, "reject")

    # Background library
    for i in range(60):
        _analysed(_owned(f"bg {i}", artist=f"BgArt{i}", bpm=122, key="4A"), _unit(0.75 * genre + 0.65 * rdir()))

    # Candidate library tracks to rank: one true Peak match, one sibling-like, one rejected-like
    cand_good = _owned("cand good", artist="GoodCand", bpm=126, key="2B")
    _analysed(cand_good, _unit(c_a + 0.16 * rdir()), descriptors=desc_a)
    cand_rej = _owned("cand rejected vibe", artist="RejCand", bpm=126, key="8A")
    _analysed(cand_rej, _unit(c_rej + 0.10 * rdir()), descriptors=desc_rej)
    cand_sib = _owned("cand sibling vibe", artist="SibCand", bpm=118, key="8A")
    _analysed(cand_sib, _unit(c_b + 0.16 * rdir()), descriptors=desc_b)

    class Empty(Source):
        name = "empty"

    monkeypatch.setattr(recommend, "all_sources", lambda: [Empty()])
    recommend.recommend(cid_a)

    recs = {
        r["track_id"]: r
        for r in db.rows("SELECT track_id, score, key FROM recommendations WHERE crate_id=? AND scope='library'", (cid_a,))
    }
    assert recs[cand_good]["key"] is None  # whole-crate scoring omits Camelot key
    assert recs[cand_good]["score"] > recs[cand_rej]["score"] > recs[cand_sib]["score"]

    # Explore (seed_track_id != 0) uses mix-next scoring and populates Camelot key score
    seed_id = db.one("SELECT track_id FROM crate_tracks WHERE crate_id=? LIMIT 1", (cid_a,))["track_id"]
    recommend.recommend(cid_a, seed_track_id=seed_id)
    explore_recs = {
        r["track_id"]: r
        for r in db.rows(
            "SELECT track_id, score, key, crate_fit FROM recommendations WHERE crate_id=? AND seed_id=? AND scope='library'",
            (cid_a, seed_id),
        )
    }
    assert explore_recs[cand_good]["key"] is not None
    assert explore_recs[cand_rej]["key"] == pytest.approx(1.0)  # 8A matches 8A seed
    assert explore_recs[cand_good]["key"] < 0.05  # 2B clashes with 8A seed
    assert explore_recs[cand_good]["crate_fit"] > explore_recs[cand_rej]["crate_fit"]


def test_version_aware_exclusion_allows_remix_when_original_owned(monkeypatch):
    from grooveyard.sources import Candidate, Source

    cid = crates.create("House")
    orig = _owned("Losing It", artist="Fisher", bpm=125, key="8A")
    _analysed(orig, _vec(1))
    db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid, orig))

    class MockSrc(Source):
        name = "mock"

        def for_seed(self, seed):
            return [
                Candidate("Fisher", "Losing It - 2020 Remaster", self.name, spotify_uri="spotify:track:origremaster", preview_url="https://example.com/orig.mp3"),
                Candidate("Fisher", "Losing It (Solomun Remix)", self.name, spotify_uri="spotify:track:solomunrmx", preview_url="https://example.com/rmx.mp3"),
            ]

    monkeypatch.setattr(recommend, "all_sources", lambda: [MockSrc()])
    monkeypatch.setattr(audio, "preview_file", lambda url: "fake.mp3")
    monkeypatch.setattr(
        audio,
        "analyse",
        lambda *a, **kw: {"embedding": _vec(1), "descriptors": {"energy": 0.8}, "bpm_est": 125.0, "key_est": "8A"},
    )

    res = recommend.recommend(cid)
    assert res["outside"] == 1
    out = db.rows(
        "SELECT t.title, t.version_key FROM recommendations r JOIN tracks t ON t.id=r.track_id"
        " WHERE r.crate_id=? AND r.scope='outside'",
        (cid,),
    )
    assert len(out) == 1
    assert out[0]["title"] == "Losing It (Solomun Remix)"
    assert out[0]["version_key"].endswith("|remix:solomun")


def test_holdout_finds_hidden_crate_tracks():
    base = _vec(1)
    cid = crates.create("Cluster")
    for i in range(10):
        v = _unit(base + 0.4 * _vec(10 + i))
        tid = _owned(f"crate {i}")
        _analysed(tid, v)
        db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid, tid))
    for i in range(150):
        _analysed(_owned(f"noise {i}"), _vec(1000 + i))
    res = recommend.holdout(cid)
    assert res["hit_rate_top20"] == pytest.approx(1.0)
    assert res["random_top20"] < 0.2
    assert res["used_contrastive"] is True
    assert res["used_colisten"] is False


def test_holdout_uses_cached_colisten_votes_without_network():
    rng = np.random.default_rng(99)

    def rdir():
        return _unit(rng.normal(size=1280))

    genre = rdir()
    cid = crates.create("Dense Pop")
    crate_tracks = []
    for i in range(10):
        tid = _owned(f"anthem {i}", artist=f"PopStar{i}", bpm=124, key="8A", spotify_uri=f"spotify:track:anthem{i:016d}")
        _analysed(tid, _unit(0.85 * genre + 0.50 * rdir()))
        db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid, tid))
        crate_tracks.append((tid, f"PopStar{i}", f"anthem {i}", f"spotify:track:anthem{i:016d}"))
    for i in range(120):
        _analysed(_owned(f"filler {i}", artist=f"Filler{i}", bpm=124, key="8A"), _unit(0.85 * genre + 0.50 * rdir()))

    res_plain = recommend.holdout(cid, top_n=20, rounds=5)
    assert res_plain["used_colisten"] is False

    # Seed SQLite cache with offline Spotify & YTM radio lists naming the other crate anthems
    for sid, artist, title, uri in crate_tracks:
        others = [{"artist": a, "title": t, "spotify_uri": u} for oid, a, t, u in crate_tracks if oid != sid]
        db.cache_put(f"spotify:radio:{uri}", others)
        db.cache_put(f"ytm:radio:{artist}|{title}".lower(), [{"artist": a, "title": t} for oid, a, t, _ in crate_tracks if oid != sid])

    res_cached = recommend.holdout(cid, top_n=20, rounds=5)
    assert res_cached["used_colisten"] is True
    assert res_cached["used_contrastive"] is True
    assert res_cached["hit_rate_top20"] == pytest.approx(1.0)
    assert res_cached["median_rank"] < res_plain["median_rank"]


def test_owned_tracks_named_by_sources_lead_library_suggestions(monkeypatch):
    from grooveyard.sources import Candidate, Source

    cid = crates.create("Peak")
    for i in range(2):
        tid = _owned(f"anthem {i}")
        _analysed(tid, _vec(i))
        db.connect().execute("INSERT INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', 0)", (cid, tid))
    for i in range(150):
        _analysed(_owned(f"noise {i}"), _vec(1000 + i))

    class Radio(Source):
        name = "radio"

        def for_seed(self, seed):
            return [Candidate("Artist", "noise 7", self.name)]

    monkeypatch.setattr(recommend, "all_sources", lambda: [Radio()])
    recommend.recommend(cid)
    top = db.rows("SELECT t.title, r.sources, r.agreement FROM recommendations r JOIN tracks t ON t.id=r.track_id"
                  " WHERE r.crate_id=? AND r.scope='library' ORDER BY r.score DESC LIMIT 1", (cid,))[0]
    assert top["title"] == "noise 7"
    assert top["sources"] == '["radio"]' and top["agreement"] > 0
