"""Tests for cue-less 3-way sync engine (`sync_state.py`) and safe DJ-app writers (`djapps.py`).

All tests run strictly inside pytest `tmp_path` and mocks — never touching real user DJ databases
or Serato folders.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mutagen
import pytest
from mutagen.id3 import COMM, GEOB, ID3, TIT2

from grooveyard import crates, db, djapps, library, sync_state


def _make_track(**overrides) -> int:
    data = {
        "title": "Original Title",
        "artist": "Original Artist",
        "album": "Original Album",
        "genre": "House",
        "label": "Label A",
        "year": 2022,
        "comment": "Warmup",
        "rating": 4,
        "bpm": 124.0,
        "key": "8A",
        "file_path": r"C:\Music\original.mp3",
    }
    data.update(overrides)
    return db.upsert_track(data)


def _write_minimal_mp3(path: Path) -> Path:
    """Write a small valid MPEG1 Layer3 128kbps 44.1kHz MP3 stream (3 frames)."""
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 413
    path.write_bytes(frame * 3)
    return path


# =====================================================================
# 1. 3-way field diff & normalization
# =====================================================================
def test_sync_fields_exclude_cues():
    assert "cues" not in sync_state.SYNC_FIELDS
    assert set(sync_state.SYNC_FIELDS) == {
        "title", "artist", "album", "genre", "label",
        "year", "comment", "rating", "bpm", "key",
    }


def test_diff_track_fields_no_changes_and_normalization():
    base = {
        "title": "Glue",
        "artist": "Bicep",
        "album": None,
        "genre": "Breakbeat",
        "label": "",
        "year": "2017",
        "comment": None,
        "rating": "5",
        "bpm": "130.00",
        "key": "8A",
    }
    local = {
        "title": "  Glue ",
        "artist": "Bicep",
        "album": "",
        "genre": "Breakbeat",
        "label": None,
        "year": 2017,
        "comment": "   ",
        "rating": 5,
        "bpm": 130.04,  # within 0.05 tolerance
        "key": "8a",
    }
    external = {
        "title": "Glue",
        "artist": "Bicep",
        "album": None,
        "genre": "Breakbeat",
        "label": "",
        "year": "2017-09-01",
        "comment": "",
        "rating": 5,
        "bpm": 129.99,  # within 0.05 of both base and local
        "key": "Am",  # Camelot 8A
    }
    diff = sync_state.diff_track_fields(base, local, external)
    assert diff.to_local == {}
    assert diff.to_external == {}
    assert diff.conflicts == []


def test_diff_track_fields_one_sided_edits_and_conflicts():
    base = {
        "title": "Latch",
        "artist": "Disclosure",
        "genre": "House",
        "year": 2012,
        "bpm": 122.0,
        "comment": "Old note",
        "rating": 3,
    }
    local = {
        "title": "Latch (VIP)",      # local-only edit
        "artist": "Disclosure",
        "genre": "Deep House",       # conflict: both edited differently
        "year": 2012,
        "bpm": 122.0,
        "comment": "",               # local cleared comment
        "rating": 5,                 # both edited to 5 -> convergent, no conflict
    }
    external = {
        "title": "Latch",
        "artist": "Disclosure",
        "genre": "UK Garage",        # conflict: both edited differently
        "year": 2013,                # external-only edit
        "bpm": 122.25,               # external-only edit (> 0.05 tolerance)
        "comment": "Old note",
        "rating": 5,                 # convergent
    }
    diff = sync_state.diff_track_fields(base, local, external)
    assert diff.to_local == {"year": 2013, "bpm": 122.25}
    assert diff.to_external == {"title": "Latch (VIP)", "comment": None}
    assert diff.conflicts == [
        {
            "field": "genre",
            "base_value": "House",
            "local_value": "Deep House",
            "external_value": "UK Garage",
        }
    ]


def test_diff_track_fields_first_sync_behavior():
    local = {
        "title": "Track",
        "artist": "Artist",
        "album": None,          # empty local -> pull from external
        "genre": "Techno",      # non-empty local, empty external -> push to external
        "label": "Warp",        # both non-empty and different -> conflict
        "bpm": 128.0,
        "key": "9A",
    }
    external = {
        "title": "Track",
        "artist": "Artist",
        "album": "LP 1",
        "genre": "",
        "label": "Ninja Tune",
        "bpm": 128.03,          # equal within tolerance -> no-op
        "key": "Em",            # equal (9A) -> no-op
    }
    diff = sync_state.diff_track_fields({}, local, external)
    assert diff.to_local == {"album": "LP 1"}
    assert diff.to_external == {"genre": "Techno"}
    assert diff.conflicts == [
        {
            "field": "label",
            "base_value": None,
            "local_value": "Warp",
            "external_value": "Ninja Tune",
        }
    ]


# =====================================================================
# 2. 3-way playlist membership diff
# =====================================================================
def test_diff_playlist_membership_all_cases():
    # Track IDs represent every combination in the 3-way Venn diagram:
    # 1: in base, local, external (untouched)
    # 2: in base, local only (removed on external -> remove_from_local)
    # 3: in base, external only (removed on local -> remove_from_external)
    # 4: in base only (removed on both -> no-op)
    # 5: in local only (added on local -> add_to_external)
    # 6: in external only (added on external -> add_to_local)
    # 7: in local & external, not base (added on both -> no-op)
    base = {1, 2, 3, 4}
    local = {1, 2, 5, 7}
    external = {1, 3, 6, 7}

    diff = sync_state.diff_playlist_membership(base, local, external)
    assert diff.add_to_local == {6}
    assert diff.remove_from_local == {2}
    assert diff.add_to_external == {5}
    assert diff.remove_from_external == {3}

    # Applying the diff converges both sides to the exact same set
    merged_local = (local | diff.add_to_local) - diff.remove_from_local
    merged_external = (external | diff.add_to_external) - diff.remove_from_external
    assert merged_local == merged_external == {1, 5, 6, 7}


# =====================================================================
# 3. Baselines, conflicts & resolution persistence
# =====================================================================
def test_link_and_track_baselines_and_tx_safety():
    t1 = _make_track(file_path=r"C:\m\1.mp3")
    t2 = _make_track(file_path=r"C:\m\2.mp3", title="Two")
    cid = crates.create("Peak", [{"kind": "serato", "ref": "Peak", "name": "Peak"}])
    lid = crates.links(cid)[0]["id"]

    # Calling helpers inside an already-open db.tx() must work cleanly
    conn = db.connect()
    with db.tx(conn):
        sync_state.set_link_baseline(lid, {t1, t2}, conn=conn)
        sync_state.set_track_baseline(
            t1,
            "rekordbox",
            {"title": "Original Title", "bpm": 124.0, "cues": "ignored"},
            conn=conn,
        )

    assert sync_state.get_link_baseline(lid) == {t1, t2}
    sync_state.set_link_baseline(lid, [t2])
    assert sync_state.get_link_baseline(lid) == {t2}

    # Partial update preserves previously stored fields and ignores non-SYNC_FIELDS
    sync_state.set_track_baseline(t1, "rekordbox", {"genre": "House"})
    base = sync_state.get_track_baseline(t1, "rekordbox")
    assert base == {"title": "Original Title", "bpm": "124.0", "genre": "House"}
    assert "cues" not in base


def test_conflict_record_and_resolve_external_updates_track_and_baseline():
    tid = _make_track(title="Local Title", genre="Deep House", year=2022, bpm=124.0)
    sync_state.set_track_baseline(tid, "rekordbox", {"title": "Old Title", "genre": "House", "year": 2020})

    cids = sync_state.record_conflicts(
        tid,
        "rekordbox",
        [
            {"field": "title", "base_value": "Old Title", "local_value": "Local Title", "external_value": "RB Title"},
            {"field": "year", "base_value": 2020, "local_value": 2022, "external_value": 2024},
        ],
    )
    assert len(cids) == 2

    open_conflicts = sync_state.list_conflicts(unresolved_only=True)
    assert len(open_conflicts) == 2
    assert open_conflicts[0]["track_title"] == "Local Title"

    # Resolve title & year in favour of external
    res_title = sync_state.resolve_conflict(cids[0], "external")
    res_year = sync_state.resolve_conflict(cids[1], "external")
    assert res_title["resolution"] == "external" and res_title["resolved_at"] is not None
    assert res_year["resolution"] == "external" and res_year["resolved_at"] is not None

    track = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
    assert track["title"] == "RB Title"
    assert track["year"] == 2024
    assert "rb title" in track["song_key"]

    base = sync_state.get_track_baseline(tid, "rekordbox")
    assert base["title"] == "RB Title"
    assert base["year"] == "2024"
    assert sync_state.list_conflicts(unresolved_only=True) == []
    assert len(sync_state.list_conflicts(unresolved_only=False)) == 2

    # Next 3-way diff sees local == external == baseline -> no-op
    next_diff = sync_state.diff_track_fields(
        base,
        {"title": track["title"], "year": track["year"]},
        {"title": "RB Title", "year": 2024},
        fields=("title", "year"),
    )
    assert next_diff == sync_state.FieldDiff()


def test_conflict_resolve_local_keeps_track_and_primes_next_push():
    tid = _make_track(genre="Deep House")
    sync_state.set_track_baseline(tid, "serato", {"genre": "House"})

    [conflict_id] = sync_state.record_conflicts(
        tid,
        "serato",
        [{"field": "genre", "base_value": "House", "local_value": "Deep House", "external_value": "Tech House"}],
    )

    resolved = sync_state.resolve_conflict(conflict_id, "local")
    assert resolved["resolution"] == "local"
    assert resolved["resolved_at"] is not None

    # Local track value stays untouched
    track = db.one("SELECT genre FROM tracks WHERE id=?", (tid,))
    assert track["genre"] == "Deep House"

    # Baseline is set to external_value so the next sync pushes local -> external cleanly
    base = sync_state.get_track_baseline(tid, "serato")
    assert base["genre"] == "Tech House"

    next_diff = sync_state.diff_track_fields(
        base,
        {"genre": "Deep House"},
        {"genre": "Tech House"},
        fields=("genre",),
    )
    assert next_diff.to_external == {"genre": "Deep House"}
    assert next_diff.to_local == {}
    assert next_diff.conflicts == []

    # Re-recording a conflict on the same (track, app, field) re-opens it
    [reopened_id] = sync_state.record_conflicts(
        tid,
        "serato",
        [{"field": "genre", "base_value": "Tech House", "local_value": "Deep House", "external_value": "Minimal"}],
    )
    assert reopened_id == conflict_id
    open_now = sync_state.list_conflicts(unresolved_only=True)
    assert len(open_now) == 1 and open_now[0]["external_value"] == "Minimal"

    with pytest.raises(ValueError):
        sync_state.resolve_conflict(conflict_id, "both")
    with pytest.raises(ValueError):
        sync_state.resolve_conflict(999999, "local")


# =====================================================================
# 4. Crate removals completely decoupled from taste decisions
# =====================================================================
def test_crate_removals_decoupled_from_decisions():
    tid = _make_track(file_path=r"C:\m\t.mp3")
    cid = crates.create("Warmup")

    # Taste decision 'keep' exists; recording crate removal must NOT touch decisions
    crates.decide(cid, tid, "keep")
    assert db.one("SELECT decision FROM decisions WHERE crate_id=? AND track_id=?", (cid, tid))["decision"] == "keep"

    sync_state.record_removal(cid, tid)
    assert sync_state.removed_track_ids(cid) == {tid}
    assert db.one("SELECT decision FROM decisions WHERE crate_id=? AND track_id=?", (cid, tid))["decision"] == "keep"

    # Clearing crate removal leaves decisions intact too
    sync_state.clear_removal(cid, tid)
    assert sync_state.removed_track_ids(cid) == set()
    assert db.one("SELECT decision FROM decisions WHERE crate_id=? AND track_id=?", (cid, tid))["decision"] == "keep"

    # Recording removal for a track with no decision does not create any decision row
    tid2 = _make_track(file_path=r"C:\m\t2.mp3", title="Second")
    sync_state.record_removal(cid, tid2)
    assert sync_state.removed_track_ids(cid) == {tid2}
    assert db.one("SELECT * FROM decisions WHERE crate_id=? AND track_id=?", (cid, tid2)) is None


# =====================================================================
# 5. Serato multi-drive `.crate` writer & round-trip
# =====================================================================
def test_serato_encode_and_multi_drive_round_trip(tmp_path, monkeypatch):
    c_root = tmp_path / "drive_c" / "_Serato_"
    e_root = tmp_path / "drive_e" / "_Serato_"
    roots = [c_root, e_root]

    drive_map = {c_root: "C:", e_root: "E:"}
    monkeypatch.setattr(djapps, "_root_drive", lambda r: drive_map[r])

    stem = "Dance%%Party Peak"
    initial_paths = [
        r"C:\Users\dj\Music\Disclosure\Latch.mp3",
        r"E:\Tracks\Bicep\Glue.flac",
        r"c:\users\dj\music\disclosure\latch.mp3",  # duplicate (different case)
        r"E:\Tracks\Four Tet\Baby.mp3",
        "spotify:track:abc123",                     # non-local -> skipped
        "",
        r"Z:\Unmapped\Other.mp3",                   # drive not in roots -> skipped safely
    ]

    res = djapps.write_serato_crate(stem, initial_paths, roots=roots)
    assert res["ref"] == stem
    assert res["tracks"] == 3
    assert len(res["written"]) == 2
    assert res["cleared"] == []
    assert "spotify:track:abc123" in res["skipped"]
    assert r"Z:\Unmapped\Other.mp3" in res["skipped"]

    # No leftover .tmp files
    assert list(tmp_path.rglob("*.tmp")) == []

    # Exact round-trip via serato_paths
    read_back = djapps.serato_paths(stem, roots=roots)
    assert read_back == [
        r"C:\Users\dj\Music\Disclosure\Latch.mp3",
        r"E:\Tracks\Bicep\Glue.flac",
        r"E:\Tracks\Four Tet\Baby.mp3",
    ]

    # Verify binary payload uses forward slashes and no drive prefix
    e_raw = (e_root / "Subcrates" / f"{stem}.crate").read_bytes()
    tags = list(djapps._tlv(e_raw))
    assert tags[0][0] == "vrsn"
    assert tags[0][1].decode("utf-16-be") == "1.0/Serato ScratchLive Crate"
    ptrks = [
        v.decode("utf-16-be")
        for t, body in tags if t == "otrk"
        for sub, v in djapps._tlv(body) if sub == "ptrk"
    ]
    assert ptrks == ["Tracks/Bicep/Glue.flac", "Tracks/Four Tet/Baby.mp3"]

    # Remove all E: tracks; stale E: crate must be cleared so re-read does not resurrect them
    res2 = djapps.write_serato_crate(stem, [r"C:\Users\dj\Music\Disclosure\Latch.mp3"], roots=roots)
    assert res2["tracks"] == 1
    assert len(res2["cleared"]) == 1
    assert djapps.serato_paths(stem, roots=roots) == [r"C:\Users\dj\Music\Disclosure\Latch.mp3"]


# =====================================================================
# 6. Safe rekordbox write helpers (running guard, backup rotation, fake DB)
# =====================================================================
def test_is_rekordbox_running(monkeypatch):
    import psutil

    class _FakeProc:
        def __init__(self, name):
            self.info = {"name": name}

    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: [_FakeProc("explorer.exe"), _FakeProc("Rekordbox.EXE")])
    assert djapps.is_rekordbox_running() is True

    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: [_FakeProc("explorer.exe"), _FakeProc("python.exe")])
    assert djapps.is_rekordbox_running() is False


def test_backup_rekordbox_db_rotation(tmp_path):
    fake_db = tmp_path / "master.db"
    backup_dir = tmp_path / "backups"
    created: list[Path] = []

    for i in range(5):
        fake_db.write_bytes(f"db-snapshot-{i}".encode())
        b = djapps.backup_rekordbox_db(fake_db, backup_dir, keep=3)
        created.append(b)

    remaining = sorted(backup_dir.glob("master-*.db"), key=lambda p: p.name)
    assert len(remaining) == 3
    assert remaining == created[-3:]
    assert remaining[-1].read_bytes() == b"db-snapshot-4"


@dataclass
class _FakePlaylist:
    ID: str
    Name: str
    Attribute: int = 0


@dataclass
class _FakeSongPlaylist:
    ID: str
    PlaylistID: str
    ContentID: str
    TrackNo: int


class _FakeMasterDB:
    """Minimal stand-in matching pyrekordbox 0.5.0 MasterDatabase playlist write API."""

    def __init__(self, playlists: dict[str, _FakePlaylist], songs: list[_FakeSongPlaylist], valid_contents: set[str]):
        self.playlists = playlists
        self.songs = list(songs)
        self.valid_contents = set(valid_contents)
        self.added: list[tuple[str, str]] = []
        self.removed: list[tuple[str, str, str]] = []  # (playlist_id, song_id, content_id)
        self.commits = 0
        self.closed = False

    def get_playlist(self, **kwargs):
        return self.playlists.get(str(kwargs["ID"]))

    def get_playlist_songs(self, **kwargs):
        pid = str(kwargs["PlaylistID"])
        return [s for s in self.songs if s.PlaylistID == pid]

    def get_content(self, **kwargs):
        cid = str(kwargs["ID"])
        return SimpleNamespace(ID=cid) if cid in self.valid_contents else None

    def add_to_playlist(self, playlist, content):
        pid = playlist.ID if hasattr(playlist, "ID") else str(playlist)
        cid = str(content)
        self.added.append((pid, cid))
        self.songs.append(_FakeSongPlaylist(ID=f"sp-new-{len(self.added)}", PlaylistID=pid, ContentID=cid, TrackNo=len(self.songs) + 1))

    def remove_from_playlist(self, playlist, song):
        pid = playlist.ID if hasattr(playlist, "ID") else str(playlist)
        self.removed.append((pid, song.ID, song.ContentID))
        self.songs = [s for s in self.songs if s.ID != song.ID]

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


def test_write_rekordbox_playlist_blocks_when_running(monkeypatch):
    monkeypatch.setattr(djapps, "is_rekordbox_running", lambda: True)
    fake_db = _FakeMasterDB({"10": _FakePlaylist("10", "Peak")}, [], {"100"})
    with pytest.raises(RuntimeError, match="rekordbox is running"):
        djapps.write_rekordbox_playlist("10", ["100"], rb_db=fake_db, check_running=True)
    assert fake_db.added == [] and fake_db.commits == 0


def test_write_rekordbox_playlist_add_remove_skip_and_commit(monkeypatch):
    monkeypatch.setattr(djapps, "is_rekordbox_running", lambda: False)
    fake_db = _FakeMasterDB(
        playlists={
            "10": _FakePlaylist("10", "Peak", Attribute=0),
            "20": _FakePlaylist("20", "Smart", Attribute=4),
            "30": _FakePlaylist("30", "Folder", Attribute=1),
        },
        songs=[
            _FakeSongPlaylist("sp1", "10", "100", 1),
            _FakeSongPlaylist("sp2", "10", "200", 2),
            _FakeSongPlaylist("sp3", "10", "300", 3),
        ],
        valid_contents={"100", "200", "300", "400", "500"},
    )

    res = djapps.write_rekordbox_playlist("10", ["100", "400", "500", "999_missing"], rb_db=fake_db)
    # 300 (TrackNo 3) removed before 200 (TrackNo 2) -> reverse TrackNo order
    assert fake_db.removed == [("10", "sp3", "300"), ("10", "sp2", "200")]
    assert fake_db.added == [("10", "400"), ("10", "500")]
    assert fake_db.commits == 1
    assert fake_db.closed is False  # caller owns injected rb_db
    assert res["removed"] == ["300", "200"]
    assert res["added"] == ["400", "500"]
    assert res["skipped"] == ["999_missing"]

    # Second call with identical tracks is a no-op (no unnecessary commit)
    res_noop = djapps.write_rekordbox_playlist("10", ["100", "400", "500"], rb_db=fake_db)
    assert res_noop["added"] == [] and res_noop["removed"] == []
    assert fake_db.commits == 1

    # Smart playlists, folders, and missing playlists raise ValueError
    with pytest.raises(ValueError):
        djapps.write_rekordbox_playlist("20", ["100"], rb_db=fake_db)
    with pytest.raises(ValueError):
        djapps.write_rekordbox_playlist("30", ["100"], rb_db=fake_db)
    with pytest.raises(ValueError):
        djapps.write_rekordbox_playlist("999", ["100"], rb_db=fake_db)


def test_write_rekordbox_playlist_backs_up_before_opening_real_db(tmp_path, monkeypatch):
    import pyrekordbox

    fake_master = tmp_path / "master.db"
    fake_master.write_bytes(b"fake-rekordbox-sqlite")
    backup_dir = tmp_path / "rb_backups"

    fake_db = _FakeMasterDB({"10": _FakePlaylist("10", "Peak")}, [], {"100"})
    opened_after_backup: list[bool] = []

    def _fake_master_cls():
        opened_after_backup.append(len(list(backup_dir.glob("master-*.db"))) == 1)
        return fake_db

    monkeypatch.setattr(djapps, "is_rekordbox_running", lambda: False)
    monkeypatch.setattr(djapps, "_rekordbox_db_path", lambda: fake_master)
    monkeypatch.setattr(pyrekordbox, "MasterDatabase", _fake_master_cls)

    res = djapps.write_rekordbox_playlist("10", ["100"], backup_dir=backup_dir)
    assert opened_after_backup == [True]
    assert res["backup"] is not None and Path(res["backup"]).is_file()
    assert fake_db.added == [("10", "100")]
    assert fake_db.commits == 1
    assert fake_db.closed is True


# =====================================================================
# 7. Cue-safe standard audio tag writer
# =====================================================================
def test_write_audio_tags_updates_standard_tags_and_preserves_serato_geob(tmp_path):
    mp3 = _write_minimal_mp3(tmp_path / "track.mp3")
    cue_blob = b"\x01\x01SERATO_HOT_CUES_DO_NOT_TOUCH\x00\xff"
    raw = ID3()
    raw.add(TIT2(encoding=3, text=["Old Title"]))
    raw.add(COMM(encoding=3, lang="XXX", desc="", text=["Legacy DJ note"]))
    raw.add(COMM(encoding=3, lang="eng", desc="iTunNORM", text=["00000123"]))
    raw.add(GEOB(encoding=0, mime="application/octet-stream", desc="Serato Markers2", data=cue_blob))
    raw.save(str(mp3))

    written = djapps.write_audio_tags(
        mp3,
        {
            "title": "New Title",
            "artist": "New Artist",
            "album": "New Album",
            "genre": "House",
            "label": "Defected",
            "year": 2024,
            "comment": "Peak hour acid bassline",
            "bpm": 128.0,
            "key": "8A",
            "cues": "ignored",
        },
    )
    assert set(written) == {"title", "artist", "album", "genre", "label", "year", "comment", "bpm", "key"}

    tags = library._tags(mp3)
    assert tags["title"] == "New Title"
    assert tags["artist"] == "New Artist"
    assert tags["album"] == "New Album"
    assert tags["genre"] == "House"
    assert tags["year"] == 2024
    assert tags["bpm"] == 128.0
    assert tags["key"] == "8A"

    # Comment is readable via EasyID3 AND raw ID3 COMM::eng, with legacy empty-desc COMM::XXX replaced
    easy = mutagen.File(str(mp3), easy=True)
    assert easy["comment"] == ["Peak hour acid bassline"]
    reloaded = ID3(str(mp3))
    assert reloaded["COMM::eng"].text == ["Peak hour acid bassline"]
    assert "COMM::XXX" not in reloaded
    assert reloaded["COMM:iTunNORM:eng"].text == ["00000123"]

    # Serato GEOB cue frame MUST be byte-for-byte untouched!
    geobs = reloaded.getall("GEOB")
    assert len(geobs) == 1
    assert geobs[0].desc == "Serato Markers2"
    assert geobs[0].data == cue_blob

    # Clearing genre and comment removes only those standard tags while preserving iTunNORM & GEOB
    cleared = djapps.write_audio_tags(mp3, {"genre": None, "comment": None})
    assert set(cleared) == {"genre", "comment"}
    assert library._tags(mp3)["genre"] is None
    easy_after = mutagen.File(str(mp3), easy=True)
    assert "comment" not in easy_after
    reloaded_after = ID3(str(mp3))
    assert "COMM::eng" not in reloaded_after
    assert reloaded_after["COMM:iTunNORM:eng"].text == ["00000123"]
    assert reloaded_after.getall("GEOB")[0].data == cue_blob


def test_write_audio_tags_on_untagged_mp3(tmp_path):
    mp3 = _write_minimal_mp3(tmp_path / "fresh.mp3")
    written = djapps.write_audio_tags(mp3, {"title": "Fresh Track", "comment": "Warmup groove", "bpm": 125.5, "key": "9A"})
    assert set(written) == {"title", "comment", "bpm", "key"}
    tags = library._tags(mp3)
    assert tags["title"] == "Fresh Track"
    assert tags["bpm"] == 125.5
    assert tags["key"] == "9A"
    assert ID3(str(mp3))["COMM::eng"].text == ["Warmup groove"]
