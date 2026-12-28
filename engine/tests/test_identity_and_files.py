"""Tests for version-aware track identity, legacy DB migration, and multi-copy track_files."""
import sqlite3

import numpy as np
import pytest

from grooveyard import crates, db, library


def _owned(title: str, artist: str = "Sister Sledge", path: str | None = None, **kw) -> int:
    return db.upsert_track(
        {
            "title": title,
            "artist": artist,
            "file_path": path or f"C:\\music\\{artist} - {title}.mp3",
            **kw,
        }
    )


# ---------- find_owned & upsert_outside ----------
def test_find_owned_distinguishes_musical_versions_but_folds_packaging_noise():
    orig_id = _owned("Lost In Music", "Sister Sledge", duration_ms=295000)

    # Packaging / release noise matches Original
    assert library.find_owned("Sister Sledge", "Lost in Music - 1995 Remaster") == orig_id
    assert library.find_owned("Sister Sledge", "Lost in Music (Explicit)") == orig_id
    assert library.find_owned("Sister Sledge", "Lost in Music (Clean)") == orig_id
    assert library.find_owned("Sister Sledge", "Lost in Music (Original Mix)") == orig_id
    assert library.find_owned("Sister Sledge", "Lost in Music (Single Version)") == orig_id
    assert library.find_owned("Nile Rodgers & Sister Sledge", "Lost in Music - 1995 Remaster") == orig_id

    # Distinct musical versions do NOT match Original with exact_version=True (default)
    for variant in (
        "Lost in Music (Dimitri From Paris Remix)",
        "Lost in Music (Dimitri From Paris Club Mix)",
        "Lost in Music (Extended Mix)",
        "Lost in Music - Radio Edit",
        "Lost in Music (Dub Mix)",
        "Lost in Music (Acoustic)",
        "Lost in Music (Live at Wembley)",
        "Lost in Music (Instrumental)",
        "Lost in Music (Acapella)",
    ):
        assert library.find_owned("Sister Sledge", variant) is None
        assert library.find_owned("Sister Sledge", variant, exact_version=False) == orig_id
        assert library.find_owned_composition("Sister Sledge", variant) == orig_id


def test_find_owned_matches_same_remix_and_prefers_closest_duration():
    orig_id = _owned("Lost in Music", "Sister Sledge", path="C:\\music\\orig.mp3", duration_ms=290000)
    remix_short = _owned(
        "Lost in Music (Dimitri From Paris Remix)", "Sister Sledge", path="C:\\music\\dfp_short.mp3", duration_ms=320000
    )
    remix_long = _owned(
        "Lost in Music (Dimitri From Paris Club Mix)", "Sister Sledge", path="C:\\music\\dfp_long.mp3", duration_ms=460000
    )

    assert library.find_owned("Sister Sledge", "Lost in Music") == orig_id
    assert library.find_owned("Sister Sledge", "Lost in Music (Dimitri From Paris Remix)", duration_ms=455000) == remix_long
    assert library.find_owned("Sister Sledge", "Lost in Music (Dimitri From Paris Remix)", duration_ms=325000) == remix_short
    assert library.find_owned("Sister Sledge", "Lost in Music (Fisher Remix)") is None
    assert library.find_owned("Sister Sledge", "Lost in Music (Dimitri From Paris Dub)") is None


def test_upsert_outside_keeps_remixes_and_extended_distinct_while_folding_remasters():
    orig_id = _owned("One More Time", "Daft Punk", path="C:\\music\\omt.mp3")

    # Remaster folds into owned Original
    remaster_id = crates.upsert_outside(
        {"spotify_uri": "spotify:track:orig_rem", "title": "One More Time - 2016 Remaster", "artist": "Daft Punk"}
    )
    assert remaster_id == orig_id
    assert db.one("SELECT spotify_uri FROM tracks WHERE id=?", (orig_id,))["spotify_uri"] == "spotify:track:orig_rem"

    # Remix, Extended Mix, and Radio Edit stay distinct outside tracks
    remix_id = crates.upsert_outside(
        {"spotify_uri": "spotify:track:fisher", "title": "One More Time (Fisher Remix)", "artist": "Daft Punk"}
    )
    ext_id = crates.upsert_outside(
        {"spotify_uri": "spotify:track:ext", "title": "One More Time (Extended Mix)", "artist": "Daft Punk"}
    )
    radio_id = crates.upsert_outside(
        {"spotify_uri": "spotify:track:radio", "title": "One More Time - Radio Edit", "artist": "Daft Punk"}
    )

    assert len({orig_id, remix_id, ext_id, radio_id}) == 4
    remix_row = db.one("SELECT * FROM tracks WHERE id=?", (remix_id,))
    assert remix_row["file_path"] is None
    assert remix_row["mix_kind"] == "remix"
    assert remix_row["version_key"] == "daft punk|one more time|remix:fisher"
    assert remix_row["composition_key"] == "daft punk|one more time"
    assert remix_row["song_key"] == "daft punk|one more time"

    ext_row = db.one("SELECT * FROM tracks WHERE id=?", (ext_id,))
    assert ext_row["mix_kind"] == "extended"
    assert ext_row["version_key"] == "daft punk|one more time|extended"

    radio_row = db.one("SELECT * FROM tracks WHERE id=?", (radio_id,))
    assert radio_row["mix_kind"] == "radio"
    assert radio_row["version_key"] == "daft punk|one more time|radio"


# ---------- Legacy DB backward-compatible migration ----------
def test_legacy_db_schema_migration_backfills_versions_and_track_files(tmp_path):
    legacy_path = tmp_path / "legacy.db"
    raw = sqlite3.connect(legacy_path)
    raw.executescript(
        """
        CREATE TABLE tracks (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            artist TEXT NOT NULL DEFAULT '',
            album TEXT, genre TEXT, label TEXT, year INTEGER, comment TEXT, rating INTEGER,
            bpm REAL, key TEXT,
            duration_ms INTEGER, bitrate INTEGER,
            file_path TEXT UNIQUE,
            rekordbox_id TEXT UNIQUE,
            spotify_uri TEXT UNIQUE,
            youtube_id TEXT, cosine_id TEXT, deezer_id TEXT,
            preview_url TEXT, image_url TEXT,
            song_key TEXT NOT NULL DEFAULT '',
            added_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        CREATE INDEX tracks_song_key ON tracks(song_key);
        """
    )
    raw.execute(
        "INSERT INTO tracks (id, title, artist, bitrate, file_path, rekordbox_id, song_key, added_at, updated_at)"
        " VALUES (1, 'Lost in Music - 1995 Remaster', 'Sister Sledge', 128, 'C:\\m\\lost.mp3', 'rb-1', 'sister sledge|lost in music', 100.0, 200.0)"
    )
    raw.execute(
        "INSERT INTO tracks (id, title, artist, bitrate, file_path, rekordbox_id, song_key, added_at, updated_at)"
        " VALUES (2, 'One More Time (Fisher Remix)', 'Daft Punk', NULL, 'C:\\m\\omt.flac', NULL, 'daft punk|one more time', 110.0, 210.0)"
    )
    raw.execute(
        "INSERT INTO tracks (id, title, artist, bitrate, file_path, rekordbox_id, song_key, added_at, updated_at)"
        " VALUES (3, 'Latch (Extended Mix)', 'Disclosure', 320, 'C:\\m\\latch.mp3', 'rb-3', '', 120.0, 220.0)"
    )
    raw.execute(
        "INSERT INTO tracks (id, title, artist, spotify_uri, song_key, added_at, updated_at)"
        " VALUES (4, 'Glue (Live)', 'Bicep', 'spotify:track:glue', 'bicep|glue', 130.0, 230.0)"
    )
    raw.commit()
    raw.close()

    conn = db.connect(legacy_path)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
    assert {"composition_key", "version_key", "mix_kind"} <= cols
    indexes = {r["name"] for r in conn.execute("PRAGMA index_list(tracks)").fetchall()}
    assert {"tracks_composition_key", "tracks_version_key"} <= indexes

    t1 = dict(conn.execute("SELECT * FROM tracks WHERE id=1").fetchone())
    assert t1["composition_key"] == "sister sledge|lost in music"
    assert t1["version_key"] == "sister sledge|lost in music|original"
    assert t1["mix_kind"] == "original"

    t2 = dict(conn.execute("SELECT * FROM tracks WHERE id=2").fetchone())
    assert t2["composition_key"] == "daft punk|one more time"
    assert t2["version_key"] == "daft punk|one more time|remix:fisher"
    assert t2["mix_kind"] == "remix"

    t3 = dict(conn.execute("SELECT * FROM tracks WHERE id=3").fetchone())
    assert t3["song_key"] == "disclosure|latch"
    assert t3["composition_key"] == "disclosure|latch"
    assert t3["version_key"] == "disclosure|latch|extended"
    assert t3["mix_kind"] == "extended"

    t4 = dict(conn.execute("SELECT * FROM tracks WHERE id=4").fetchone())
    assert t4["version_key"] == "bicep|glue|live"
    assert t4["mix_kind"] == "live"

    # track_files backfilled for owned tracks only, preserving timestamps and computing quality_status
    f1 = db.files_for_track(1, conn)
    assert len(f1) == 1 and f1[0]["quality_status"] == "low" and f1[0]["is_primary"] == 1
    assert f1[0]["rekordbox_id"] == "rb-1" and f1[0]["added_at"] == 100.0 and f1[0]["updated_at"] == 200.0

    f2 = db.files_for_track(2, conn)
    assert len(f2) == 1 and f2[0]["quality_status"] == "lossless" and f2[0]["is_primary"] == 1

    f3 = db.files_for_track(3, conn)
    assert len(f3) == 1 and f3[0]["quality_status"] == "ok" and f3[0]["is_primary"] == 1

    assert db.files_for_track(4, conn) == []

    # Re-connecting is idempotent
    conn.close()
    db._local.conns.pop(str(legacy_path), None)
    conn2 = db.connect(legacy_path)
    assert len(conn2.execute("SELECT * FROM track_files").fetchall()) == 3


# ---------- quality_status, multi-copy attachment & primary election ----------
@pytest.mark.parametrize(
    "path, bitrate, expected",
    [
        ("C:\\m\\a.flac", None, "lossless"),
        ("C:\\m\\a.FLAC", 128, "lossless"),
        ("C:\\m\\a.wav", 1411, "lossless"),
        ("C:\\m\\a.aiff", None, "lossless"),
        ("C:\\m\\a.aif", None, "lossless"),
        ("C:\\m\\a.alac", None, "lossless"),
        ("C:\\m\\a.mp3", 320, "ok"),
        ("C:\\m\\a.mp3", 384, "ok"),
        ("C:\\m\\a.mp3", 256, "low"),
        ("C:\\m\\a.mp3", 128, "low"),
        ("C:\\m\\a.mp3", 0, "unknown"),
        ("C:\\m\\a.mp3", None, "unknown"),
        (None, 320, "ok"),
        (None, None, "unknown"),
    ],
)
def test_quality_status(path, bitrate, expected):
    assert db.quality_status(path, bitrate) == expected


def test_attach_file_quality_ranking_and_tracks_sync():
    tid = db.upsert_track(
        {
            "title": "Glue",
            "artist": "Bicep",
            "file_path": "C:\\m\\glue_128.mp3",
            "bitrate": 128,
            "rekordbox_id": "rb-128",
        }
    )
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue_128.mp3" and t["bitrate"] == 128 and t["rekordbox_id"] == "rb-128"

    # Better low bitrate (256 > 128) takes over
    db.attach_file(tid, "C:\\m\\glue_256.mp3", bitrate=256)
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue_256.mp3" and t["bitrate"] == 256

    # unknown > low
    db.attach_file(tid, "C:\\m\\glue_unknown.mp3", bitrate=None)
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue_unknown.mp3" and t["bitrate"] is None

    # ok (320) > unknown
    db.attach_file(tid, "C:\\m\\glue_320.mp3", bitrate=320, rekordbox_id="rb-320")
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue_320.mp3" and t["bitrate"] == 320 and t["rekordbox_id"] == "rb-320"

    # lossless > ok
    db.attach_file(tid, "C:\\m\\glue.flac", bitrate=1024, rekordbox_id="rb-flac")
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue.flac" and t["bitrate"] == 1024 and t["rekordbox_id"] == "rb-flac"

    # Attaching another low copy does NOT demote lossless primary
    db.attach_file(tid, "C:\\m\\glue_192.mp3", bitrate=192)
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["file_path"] == "C:\\m\\glue.flac" and t["rekordbox_id"] == "rb-flac"

    files = db.files_for_track(tid)
    assert len(files) == 6
    assert files[0]["file_path"] == "C:\\m\\glue.flac" and files[0]["is_primary"] == 1
    assert sum(f["is_primary"] for f in files) == 1

    # Re-upserting a secondary copy's path or rekordbox_id resolves to the same track and preserves lossless primary
    tid2 = db.upsert_track(
        {"file_path": "C:\\m\\glue_128.mp3", "bitrate": 128, "rekordbox_id": "rb-128", "genre": "Breakbeat"}
    )
    assert tid2 == tid
    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["genre"] == "Breakbeat" and t["file_path"] == "C:\\m\\glue.flac"


def test_replace_track_file_upgrades_in_place_and_preserves_history():
    tid = db.upsert_track(
        {
            "title": "Latch",
            "artist": "Disclosure",
            "file_path": "C:\\m\\latch_128.mp3",
            "bitrate": 128,
            "rekordbox_id": "rb-latch",
            "spotify_uri": "spotify:track:latch",
        }
    )
    cid = crates.create("Peak")
    crates.decide(cid, tid, "keep")
    vec = np.ones(1280, dtype=np.float32)
    db.connect().execute(
        "INSERT INTO analysis (track_id, embedding, emb_source, bpm_est, key_est, analysed_at)"
        " VALUES (?, ?, 'file', 122.0, '10A', 500.0)",
        (tid, vec.tobytes()),
    )
    db.connect().execute(
        "INSERT INTO cues (track_id, kind, slot, start_ms, name, source) VALUES (?, 'hot', 0, 15000.0, 'Drop', 'rekordbox')",
        (tid,),
    )

    # Upgrade 128 kbps MP3 -> lossless FLAC (preserving same rekordbox_id optionally)
    db.replace_track_file(tid, "C:\\m\\latch.flac", bitrate=980, rekordbox_id="rb-latch", old_file_path="C:\\m\\latch_128.mp3")

    t = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert t["id"] == tid
    assert t["file_path"] == "C:\\m\\latch.flac"
    assert t["bitrate"] == 980
    assert t["rekordbox_id"] == "rb-latch"
    assert t["spotify_uri"] == "spotify:track:latch"

    files = db.files_for_track(tid)
    assert len(files) == 1
    assert files[0]["file_path"] == "C:\\m\\latch.flac"
    assert files[0]["quality_status"] == "lossless"
    assert files[0]["is_primary"] == 1

    # Crate membership, decision, analysis, and cues all preserved on the same track_id
    assert db.one("SELECT * FROM crate_tracks WHERE crate_id=? AND track_id=?", (cid, tid)) is not None
    assert db.one("SELECT decision FROM decisions WHERE crate_id=? AND track_id=?", (cid, tid))["decision"] == "keep"
    assert db.one("SELECT bpm_est, key_est FROM analysis WHERE track_id=?", (tid,)) == {"bpm_est": 122.0, "key_est": "10A"}
    assert db.one("SELECT name FROM cues WHERE track_id=?", (tid,))["name"] == "Drop"

    # Also test same-path in-place bitrate upgrade (without old_file_path)
    tid2 = _owned("Sandstorm", "Darude", path="C:\\m\\sand.mp3", bitrate=128)
    db.replace_track_file(tid2, "C:\\m\\sand.mp3", bitrate=320)
    assert db.one("SELECT bitrate FROM tracks WHERE id=?", (tid2,))["bitrate"] == 320
    f2 = db.files_for_track(tid2)
    assert len(f2) == 1 and f2[0]["quality_status"] == "ok" and f2[0]["bitrate"] == 320


def test_merge_tracks_moves_track_files_and_elects_best_primary():
    low_id = db.upsert_track(
        {"title": "Song", "artist": "Artist", "file_path": "C:\\m\\song_128.mp3", "bitrate": 128}
    )
    hi_id = db.upsert_track(
        {
            "title": "Song",
            "artist": "Artist",
            "file_path": "C:\\m\\song.flac",
            "bitrate": 1000,
            "spotify_uri": "spotify:track:song",
        }
    )

    db.merge_tracks(low_id, hi_id)

    assert db.one("SELECT * FROM tracks WHERE id=?", (hi_id,)) is None
    kept = db.one("SELECT * FROM tracks WHERE id=?", (low_id,))
    assert kept["file_path"] == "C:\\m\\song.flac"
    assert kept["bitrate"] == 1000
    assert kept["spotify_uri"] == "spotify:track:song"

    files = db.files_for_track(low_id)
    assert len(files) == 2
    assert files[0]["file_path"] == "C:\\m\\song.flac" and files[0]["is_primary"] == 1
    assert files[1]["file_path"] == "C:\\m\\song_128.mp3" and files[1]["is_primary"] == 0


def test_prune_outside_handles_track_files_and_reelects_primary():
    # Single-copy outside folder -> pruned completely
    gone_id = _owned("Gone", "A", path="D:\\other\\gone.mp3", bitrate=320)

    # Multi-copy: inside copy (320) + outside higher-quality copy (flac) -> only outside copy pruned, inside becomes primary
    multi_id = _owned("Keep", "A", path="E:\\Music\\keep.mp3", bitrate=320)
    db.attach_file(multi_id, "D:\\temp\\keep.flac", bitrate=1000)
    assert db.one("SELECT file_path FROM tracks WHERE id=?", (multi_id,))["file_path"] == "D:\\temp\\keep.flac"

    # Crate-protected track outside folder -> kept
    crate_tid = _owned("InCrate", "A", path="D:\\other\\incrate.mp3", bitrate=320)
    cid = crates.create("Keepers")
    crates.add_track(cid, crate_tid)

    # Rekordbox track outside folder -> kept
    rb_tid = _owned("RB", "A", path="D:\\other\\rb.mp3", bitrate=320, rekordbox_id="rb-99")

    pruned = library.prune_outside(["E:\\Music"])
    assert pruned == 2  # gone.mp3 + D:\temp\keep.flac

    assert db.one("SELECT * FROM tracks WHERE id=?", (gone_id,)) is None
    assert db.files_for_track(gone_id) == []

    kept = db.one("SELECT * FROM tracks WHERE id=?", (multi_id,))
    assert kept is not None and kept["file_path"] == "E:\\Music\\keep.mp3" and kept["bitrate"] == 320
    assert [f["file_path"] for f in db.files_for_track(multi_id)] == ["E:\\Music\\keep.mp3"]

    assert db.one("SELECT * FROM tracks WHERE id=?", (crate_tid,)) is not None
    assert db.one("SELECT * FROM tracks WHERE id=?", (rb_tid,)) is not None
