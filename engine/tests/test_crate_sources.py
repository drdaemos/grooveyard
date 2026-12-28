"""A crate gathers several linked playlists; sync keeps it in step with all of them."""
import struct

from dataclasses import dataclass
from types import SimpleNamespace

from grooveyard import crates, db, djapps, sync_state


def _track(name):
    return db.upsert_track({"title": name, "artist": "A", "file_path": f"C:\\m\\{name}.mp3"})


def _fake_sources(monkeypatch, contents: dict[str, list[int]]):
    monkeypatch.setattr(crates, "_read_link", lambda link: contents[link["ref"]])


def test_sync_unions_sources_and_drops_tracks_gone_from_all(monkeypatch):
    a, b, c, kept = (_track(n) for n in "abcd")
    cid = crates.create("Peak", [{"kind": "rekordbox", "ref": "1", "name": "rb"}, {"kind": "serato", "ref": "x.crate", "name": "se"}])
    _fake_sources(monkeypatch, {"1": [a, b], "x.crate": [b, c]})
    crates.sync(cid)
    crates.decide(cid, kept, "keep")
    in_crate = lambda: {r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))}
    assert in_crate() == {a, b, c, kept}
    _fake_sources(monkeypatch, {"1": [a], "x.crate": [c]})  # b left both sources
    crates.sync(cid)
    assert in_crate() == {a, c, kept}


def test_removed_track_stays_out_and_unlinking_drops_its_tracks(monkeypatch):
    a, b = _track("a"), _track("b")
    cid = crates.create("Ramp Up", [{"kind": "rekordbox", "ref": "1", "name": "rb"}, {"kind": "serato", "ref": "s", "name": "se"}])
    _fake_sources(monkeypatch, {"1": [a, b], "s": [b]})
    crates.sync(cid)
    crates.remove_track(cid, a)
    crates.sync(cid)
    tracks = lambda: {r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))}
    assert tracks() == {b}
    crates.add_track(cid, a)  # adding by hand undoes the removal
    assert tracks() == {a, b}
    rb = next(l for l in crates.links(cid) if l["kind"] == "rekordbox")
    crates.remove_link(cid, rb["id"])
    assert tracks() == {a, b}  # a is manual now, b is still in the Serato crate


def test_one_failing_source_does_not_stop_the_others(monkeypatch):
    a = _track("a")
    cid = crates.create("Mixed", [{"kind": "rekordbox", "ref": "1", "name": "rb"}, {"kind": "serato", "ref": "bad", "name": "broken"}])

    def read(link):
        if link["ref"] == "bad":
            raise OSError("crate file missing")
        return [a]

    monkeypatch.setattr(crates, "_read_link", read)
    res = crates.sync(cid)
    assert res["links"]["rb"] == 1 and res["links"]["broken"].startswith("error")
    assert db.one("SELECT error FROM crate_links WHERE ref='bad'")["error"] == "crate file missing"


def _crate_bytes(paths):
    def rec(tag, payload):
        return tag.encode() + struct.pack(">I", len(payload)) + payload

    body = rec("vrsn", "1.0/Serato ScratchLive Crate".encode("utf-16-be"))
    for p in paths:
        body += rec("otrk", rec("ptrk", p.encode("utf-16-be")))
    return body


def test_serato_crate_paths_are_relative_to_their_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(djapps, "serato_roots", lambda: [])
    crate = tmp_path / "_Serato_" / "Subcrates" / "Dance \u241b\u241b2f Ramp Up.crate"
    crate.parent.mkdir(parents=True)
    crate.write_bytes(_crate_bytes(["Music/Disclosure/Latch.mp3", "Music/Bicep/Glue.mp3"]))
    drive = str(tmp_path)[:2]
    expected = [drive + r"\Music\Disclosure\Latch.mp3", drive + r"\Music\Bicep\Glue.mp3"]
    assert djapps.serato_paths(str(crate)) == expected
    assert djapps._crate_name(crate.stem) == "Dance / Ramp Up"


def test_a_serato_crate_on_several_drives_is_one_crate(tmp_path, monkeypatch):
    stem = "Dance%%Party Peak"
    roots = [tmp_path / d / "_Serato_" for d in ("one", "two")]
    for root, songs in zip(roots, (["Music/a.mp3", "Music/b.mp3"], ["Music/b.mp3", "Music/c.mp3"])):
        (root / "Subcrates").mkdir(parents=True)
        (root / "Subcrates" / f"{stem}.crate").write_bytes(_crate_bytes(songs))
    monkeypatch.setattr(djapps, "serato_roots", lambda: roots)
    assert [(c["ref"], c["name"], len(c["drives"])) for c in djapps.serato_crates()] == [(stem, "Dance › Party Peak", 2)]
    drive = str(tmp_path)[:2]
    assert djapps.serato_paths(stem) == [drive + rf"\Music\{n}.mp3" for n in "abc"]


def test_old_per_drive_serato_links_merge_into_one():
    cid = crates.create("Peak")
    conn = db.connect()
    for ref, name in ((r"C:\Users\me\Music\_Serato_\Subcrates\Peak.crate", "Peak (C:)"), (r"E:\_Serato_\Subcrates\Peak.crate", "Peak (E:)")):
        conn.execute("INSERT INTO crate_links (crate_id, kind, ref, name) VALUES (?, 'serato', ?, ?)", (cid, ref, name))
    db._merge_serato_links(conn)
    assert [(l["ref"], l["name"]) for l in crates.links(cid)] == [("Peak", "Peak")]


def test_remove_track_uses_tombstone_without_polluting_decisions(monkeypatch):
    a, b = _track("a"), _track("b")
    cid = crates.create("Peak", [{"kind": "rekordbox", "ref": "1", "name": "rb"}])
    _fake_sources(monkeypatch, {"1": [a, b]})
    crates.sync(cid)

    crates.remove_track(cid, a)
    # Tombstone recorded in crate_removals; NO 'reject' row inserted into decisions
    assert sync_state.removed_track_ids(cid) == {a}
    assert db.one("SELECT * FROM decisions WHERE crate_id=? AND track_id=?", (cid, a)) is None

    # Track stays out on subsequent syncs
    crates.sync(cid)
    in_crate = {r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))}
    assert in_crate == {b}

    # Re-adding by hand clears the tombstone
    crates.add_track(cid, a)
    assert sync_state.removed_track_ids(cid) == set()

    # Removing again then deciding 'keep' also clears the tombstone
    crates.remove_track(cid, a)
    assert sync_state.removed_track_ids(cid) == {a}
    crates.decide(cid, a, "keep")
    assert sync_state.removed_track_ids(cid) == set()


def test_taste_reject_does_not_block_linked_playlist_sync_or_touch_removals(monkeypatch):
    a, b = _track("a"), _track("b")
    cid = crates.create("Warmup", [{"kind": "serato", "ref": "Warmup", "name": "Warmup"}])

    # User rejected recommendation `a` earlier, then explicitly added `a` in their Serato crate
    crates.decide(cid, a, "reject")
    assert sync_state.removed_track_ids(cid) == set()

    _fake_sources(monkeypatch, {"Warmup": [a, b]})
    crates.sync(cid)

    in_crate = {r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))}
    assert in_crate == {a, b}
    assert sync_state.removed_track_ids(cid) == set()
    # Taste decision row stays intact
    assert db.one("SELECT decision FROM decisions WHERE crate_id=? AND track_id=?", (cid, a))["decision"] == "reject"


def test_sync_populates_and_updates_crate_link_baseline(monkeypatch):
    a, b, c = _track("a"), _track("b"), _track("c")
    cid = crates.create("Set", [{"kind": "rekordbox", "ref": "1", "name": "rb"}, {"kind": "serato", "ref": "s", "name": "se"}])
    _fake_sources(monkeypatch, {"1": [a, b], "s": [b, c]})
    crates.sync(cid)

    link_by_kind = {l["kind"]: l["id"] for l in crates.links(cid)}
    assert sync_state.get_link_baseline(link_by_kind["rekordbox"]) == {a, b}
    assert sync_state.get_link_baseline(link_by_kind["serato"]) == {b, c}

    _fake_sources(monkeypatch, {"1": [a], "s": [c]})
    crates.sync(cid)
    assert sync_state.get_link_baseline(link_by_kind["rekordbox"]) == {a}
    assert sync_state.get_link_baseline(link_by_kind["serato"]) == {c}


@dataclass
class _FakeRBPlaylist:
    ID: str
    Name: str
    Attribute: int = 0


@dataclass
class _FakeRBSong:
    ID: str
    PlaylistID: str
    ContentID: str
    TrackNo: int


class _FakeRBDB:
    def __init__(self, playlists, songs, valid_contents):
        self.playlists = playlists
        self.songs = list(songs)
        self.valid_contents = set(valid_contents)
        self.added = []
        self.removed = []
        self.commits = 0

    def get_playlist(self, **kwargs):
        return self.playlists.get(str(kwargs["ID"]))

    def get_playlist_songs(self, **kwargs):
        pid = str(kwargs["PlaylistID"])
        return [s for s in self.songs if s.PlaylistID == pid]

    def get_content(self, **kwargs):
        cid = str(kwargs["ID"])
        return SimpleNamespace(ID=cid) if cid in self.valid_contents else None

    def add_to_playlist(self, playlist, content):
        pid = playlist.ID
        cid = str(content)
        self.added.append((pid, cid))
        self.songs.append(_FakeRBSong(ID=f"sp-new-{len(self.added)}", PlaylistID=pid, ContentID=cid, TrackNo=len(self.songs) + 1))

    def remove_from_playlist(self, playlist, song):
        self.removed.append((playlist.ID, song.ContentID))
        self.songs = [s for s in self.songs if s.ID != song.ID]

    def commit(self):
        self.commits += 1


def test_push_djapp_links_writes_serato_and_rekordbox_and_skips_unowned(tmp_path, monkeypatch):
    drive = str(tmp_path)[:2]
    serato_root = tmp_path / "_Serato_"
    monkeypatch.setattr(djapps, "_root_drive", lambda _r: drive)
    monkeypatch.setattr(djapps, "is_rekordbox_running", lambda: False)

    owned_rb = db.upsert_track({"title": "Owned RB", "artist": "A", "file_path": rf"{drive}\Music\rb.mp3", "rekordbox_id": "101"})
    owned_only = db.upsert_track({"title": "Owned Local", "artist": "B", "file_path": rf"{drive}\Music\local.mp3"})
    unowned = db.upsert_track({"title": "Stream Only", "artist": "C", "spotify_uri": "spotify:track:stream1"})

    cid = crates.create(
        "Club",
        [
            {"kind": "serato", "ref": "Club", "name": "Club Serato"},
            {"kind": "rekordbox", "ref": "42", "name": "Club RB"},
        ],
    )
    for tid in (owned_rb, owned_only, unowned):
        crates.add_track(cid, tid)

    fake_rb = _FakeRBDB(
        playlists={"42": _FakeRBPlaylist("42", "Club RB")},
        songs=[_FakeRBSong("sp1", "42", "999", 1)],  # stale track to remove
        valid_contents={"101", "999"},
    )

    res = crates.push_djapp_links(cid, serato_roots=[serato_root], rb_db=fake_rb)
    assert res["errors"] == {}

    # Serato: wrote both owned tracks, skipped 1 unowned streaming track
    se = res["serato"]["Club Serato"]
    assert se["written_tracks"] == 2
    assert se["unowned_skipped"] == 1
    assert djapps.serato_paths("Club", roots=[serato_root]) == [
        rf"{drive}\Music\rb.mp3",
        rf"{drive}\Music\local.mp3",
    ]

    # rekordbox: added 101, removed stale 999, skipped owned_only (unmapped) & unowned
    rb = res["rekordbox"]["Club RB"]
    assert rb["written_tracks"] == 1
    assert rb["unowned_or_unmapped_skipped"] == 2
    assert rb["added"] == ["101"]
    assert rb["removed"] == ["999"]
    assert fake_rb.commits == 1

    # Baselines & crate_link_tracks updated to match what was actually pushed
    link_by_kind = {l["kind"]: l["id"] for l in crates.links(cid)}
    assert sync_state.get_link_baseline(link_by_kind["serato"]) == {owned_rb, owned_only}
    assert sync_state.get_link_baseline(link_by_kind["rekordbox"]) == {owned_rb}
    rb_lt = {r["track_id"] for r in db.rows("SELECT track_id FROM crate_link_tracks WHERE link_id=?", (link_by_kind["rekordbox"],))}
    assert rb_lt == {owned_rb}


def test_push_djapp_links_isolates_rekordbox_running_error_and_sync_stays_readonly(tmp_path, monkeypatch):
    drive = str(tmp_path)[:2]
    serato_root = tmp_path / "_Serato_"
    monkeypatch.setattr(djapps, "_root_drive", lambda _r: drive)

    owned = db.upsert_track({"title": "Track", "artist": "A", "file_path": rf"{drive}\Music\t.mp3", "rekordbox_id": "101"})
    cid = crates.create(
        "Peak",
        [
            {"kind": "serato", "ref": "Peak", "name": "Peak SE"},
            {"kind": "rekordbox", "ref": "42", "name": "Peak RB"},
        ],
    )
    crates.add_track(cid, owned)

    # Default crates.sync() stays read-only on DJ apps (does not push)
    called_push = []
    monkeypatch.setattr(crates, "_read_link", lambda _l: [owned])
    orig_push = crates.push_djapp_links
    monkeypatch.setattr(crates, "push_djapp_links", lambda *a, **kw: called_push.append(True) or orig_push(*a, **kw))
    crates.sync(cid)
    assert called_push == []

    # When rekordbox is running, rekordbox link records error while Serato still pushes cleanly
    monkeypatch.setattr(crates, "push_djapp_links", orig_push)
    monkeypatch.setattr(djapps, "is_rekordbox_running", lambda: True)
    fake_rb = _FakeRBDB({"42": _FakeRBPlaylist("42", "Peak RB")}, [], {"101"})
    res = crates.push_djapp_links(cid, serato_roots=[serato_root], rb_db=fake_rb, check_rekordbox_running=True)
    assert "Peak RB" in res["errors"] and "rekordbox is running" in res["errors"]["Peak RB"]
    assert res["serato"]["Peak SE"]["written_tracks"] == 1
    assert djapps.serato_paths("Peak", roots=[serato_root]) == [rf"{drive}\Music\t.mp3"]
    assert db.one("SELECT error FROM crate_links WHERE kind='rekordbox' AND crate_id=?", (cid,))["error"].startswith("rekordbox is running")
