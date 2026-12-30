"""Links that sync both ways: a change in the crate or in the playlist reaches the other side."""
import ntpath

import pytest

from grooveyard import crates, db, djapps, spotify, sync_state


def _in_crate(cid):
    return {r["title"] for r in db.rows("SELECT t.title FROM crate_tracks c JOIN tracks t ON t.id=c.track_id WHERE c.crate_id=?", (cid,))}


def _id(title):
    return db.one("SELECT id FROM tracks WHERE title=?", (title,))["id"]


def _two_way(cid):
    for link in crates.links(cid):
        crates.set_two_way(cid, link["id"], True)


def _error(cid, kind):
    return next(l["error"] for l in crates.links(cid) if l["kind"] == kind)


@pytest.fixture
def serato(tmp_path, monkeypatch):
    """Serato folders on C: and E:. Track files count as present while their drive is connected."""
    roots = {d: tmp_path / d / "_Serato_" for d in "CE"}
    for root in roots.values():
        (root / "Subcrates").mkdir(parents=True)

    class Serato:
        connected = ["C", "E"]
        running = False

        def file(self, drive, name="Peak"):
            return roots[drive] / "Subcrates" / f"{name}.crate"

        def write(self, drive, *names, name="Peak"):
            self.file(drive, name).write_bytes(djapps.encode_serato_crate([f"Music/{n}" for n in names]))

        def paths(self, name="Peak"):
            return [p.rsplit("\\", 1)[-1] for p in djapps.serato_paths(name)]

    app = Serato()
    monkeypatch.setattr(djapps, "serato_roots", lambda: [roots[d] for d in app.connected])
    monkeypatch.setattr(djapps, "_root_drive", lambda root: f"{root.parent.name}:")
    monkeypatch.setattr(djapps, "is_serato_running", lambda: app.running)
    monkeypatch.setattr(djapps, "norm_path", lambda p: p.replace("/", "\\"))
    monkeypatch.setattr(djapps, "_tags", lambda p: {"title": str(p).rsplit("\\", 1)[-1], "artist": "A"})
    for fn in ("splitdrive", "normcase"):
        monkeypatch.setattr(djapps.os.path, fn, getattr(ntpath, fn))
    real = djapps.os.path.exists
    monkeypatch.setattr(djapps.os.path, "exists", lambda p: str(p)[0] in app.connected if str(p)[1:2] == ":" else real(p))
    return app


@pytest.fixture
def playlist(monkeypatch):
    """A Spotify playlist, as a list of track names; the track URI ends in the name."""
    held: list[str] = []
    monkeypatch.setattr(spotify, "cookie", lambda: "sp_dc=x")
    monkeypatch.setattr(spotify, "playlist_name", lambda ref: "Peak")
    monkeypatch.setattr(spotify, "playlist_previews", lambda ref: {})
    monkeypatch.setattr(spotify, "playlist_tracks", lambda ref: [{"spotify_uri": f"spotify:track:{n}", "title": n, "artist": "A"} for n in held])
    monkeypatch.setattr(spotify, "add_to_playlist", lambda ref, uris: held.extend(u.rsplit(":", 1)[1] for u in uris))

    def remove(ref, uris):
        held[:] = [n for n in held if f"spotify:track:{n}" not in uris]

    monkeypatch.setattr(spotify, "remove_from_playlist", remove)
    monkeypatch.setattr(
        spotify, "search",
        lambda artist, title: [] if title.startswith("unknown") else [{"spotify_uri": f"spotify:track:{title}", "title": title, "artist": artist}],
    )
    return held


REF = "spotify:playlist:" + "p" * 22


def _both(*extra):
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF, "name": "Peak"}, {"kind": "serato", "ref": "Peak", "name": "Peak"}])
    _two_way(cid)
    crates.sync(cid)
    return cid


def _own(name, drive="E"):
    return db.upsert_track({"title": name, "artist": "A", "file_path": f"{drive}:\\Music\\{name}"})


def _later(monkeypatch, seconds=3600):
    now = crates.time.time()
    monkeypatch.setattr(crates.time, "time", lambda: now + seconds)


def test_both_sides_end_up_with_the_same_tracks(serato, playlist):
    _own("a.mp3")
    playlist += ["a.mp3", "stream"]
    serato.write("E", "b.mp3")
    cid = _both()
    assert _in_crate(cid) == {"a.mp3", "stream", "b.mp3"}
    assert sorted(playlist) == ["a.mp3", "b.mp3", "stream"]
    assert serato.paths() == ["b.mp3", "a.mp3"]  # "stream" has no file
    crates.sync(cid)  # a second sync has nothing to do
    assert sorted(playlist) == ["a.mp3", "b.mp3", "stream"] and serato.paths() == ["b.mp3", "a.mp3"]
    assert _error(cid, "spotify") is None and _error(cid, "serato") is None


def test_a_removal_in_serato_reaches_spotify_and_the_other_way(serato, playlist, monkeypatch):
    for n in ("a.mp3", "b.mp3", "c.mp3"):
        _own(n)
    playlist += ["a.mp3", "b.mp3", "c.mp3"]
    cid = _both()
    assert len(serato.paths()) == 3
    serato.write("E", "b.mp3", "c.mp3")
    crates.sync(cid)
    assert playlist == ["b.mp3", "c.mp3"] and _in_crate(cid) == {"b.mp3", "c.mp3"}
    playlist.remove("b.mp3")
    crates.sync(cid)
    assert serato.paths() == ["c.mp3"] and _in_crate(cid) == {"c.mp3"}
    _later(monkeypatch)
    playlist.append("a.mp3")  # added again by hand
    crates.sync(cid)
    assert serato.paths() == ["c.mp3", "a.mp3"] and _in_crate(cid) == {"a.mp3", "c.mp3"}


def test_a_removal_in_the_crate_reaches_both(serato, playlist):
    _own("a.mp3"), _own("b.mp3")
    playlist += ["a.mp3", "b.mp3"]
    cid = _both()
    crates.remove_track(cid, _id("a.mp3"))
    crates.sync(cid)
    assert playlist == ["b.mp3"] and serato.paths() == ["b.mp3"] and _in_crate(cid) == {"b.mp3"}


def test_a_track_removed_and_added_again_before_a_sync_stays(serato, playlist):
    _own("a.mp3"), _own("b.mp3")
    playlist += ["a.mp3", "b.mp3"]
    cid = _both()
    crates.remove_track(cid, _id("a.mp3"))
    crates.add_track(cid, _id("a.mp3"))
    crates.sync(cid)
    assert sorted(playlist) == ["a.mp3", "b.mp3"] and _in_crate(cid) == {"a.mp3", "b.mp3"}


def test_spotify_still_listing_a_removed_track_does_not_bring_it_back(playlist):
    playlist += ["a", "b"]
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF}])
    _two_way(cid)
    crates.sync(cid)
    crates.remove_track(cid, _id("a"))
    playlist.append("a")
    crates.sync(cid)
    assert _in_crate(cid) == {"b"} and playlist == ["b"]


def test_a_track_just_added_but_not_listed_yet_is_neither_lost_nor_doubled(playlist, monkeypatch):
    playlist += ["a"]
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF}])
    _two_way(cid)
    crates.sync(cid)
    b = db.upsert_track({"title": "b", "artist": "A", "spotify_uri": "spotify:track:b"})
    crates.decide(cid, b, "keep")
    assert playlist == ["a", "b"]
    playlist.remove("b")
    crates.sync(cid)
    assert _in_crate(cid) == {"a", "b"} and playlist == ["a"]
    playlist.append("b")
    crates.sync(cid)
    _later(monkeypatch)
    playlist.remove("b")  # now a real removal
    crates.sync(cid)
    assert _in_crate(cid) == {"a"}


def test_a_playlist_that_reads_as_empty_removes_nothing(serato, playlist):
    _own("a.mp3")
    playlist += ["a.mp3", "b"]
    cid = _both()
    held = list(playlist)
    playlist.clear()
    crates.sync(cid)
    assert _in_crate(cid) == set(held) and serato.paths() == ["a.mp3"]
    assert "came back empty" in _error(cid, "spotify")
    serato.write("E")
    playlist += held
    crates.sync(cid)
    assert _in_crate(cid) == set(held) and "came back empty" not in (_error(cid, "spotify") or "")


def test_serato_open_leaves_its_crate_alone_until_the_next_sync(serato, playlist):
    _own("a.mp3")
    playlist += ["a.mp3"]
    serato.write("E", "b.mp3")
    serato.running = True
    before = serato.file("E").read_bytes()
    cid = _both()
    assert serato.file("E").read_bytes() == before
    assert "Serato is open" in _error(cid, "serato")
    assert sorted(playlist) == ["a.mp3", "b.mp3"]  # Spotify still got its part
    serato.running = False
    crates.sync(cid)
    assert serato.paths() == ["b.mp3", "a.mp3"] and _error(cid, "serato") is None


def test_serato_ignoring_a_write_does_not_remove_tracks(serato, playlist):
    _own("a.mp3"), _own("c.mp3")
    playlist += ["a.mp3", "c.mp3"]
    serato.write("E", "b.mp3")
    cid = _both()
    serato.write("E", "b.mp3")  # Serato wrote its old state over the edit
    crates.sync(cid)
    assert _in_crate(cid) == {"a.mp3", "b.mp3", "c.mp3"} and len(playlist) == 3
    assert "did not take" in _error(cid, "serato")
    assert set(serato.paths()) == {"a.mp3", "b.mp3", "c.mp3"}


def test_a_single_pushed_track_can_still_be_removed_in_serato_later(serato, playlist):
    _own("a.mp3")
    playlist += ["a.mp3"]
    serato.write("E", "b.mp3")
    cid = _both()
    serato.write("E", "a.mp3", "b.mp3")  # Serato took it and wrote its own file
    crates.sync(cid)
    serato.write("E", "b.mp3")
    crates.sync(cid)
    assert _in_crate(cid) == {"b.mp3"} and playlist == ["b.mp3"]


def test_edit_keeps_columns_order_and_unknown_records_and_backs_up(serato, data_dir):
    enc = djapps._encode_tlv
    old = (
        enc("vrsn", "1.0/Serato ScratchLive Crate".encode("utf-16-be"))
        + enc("ovct", enc("tvcn", "bpm".encode("utf-16-be")))
        + b"".join(enc("otrk", enc("ptrk", f"Music/{n}".encode("utf-16-be"))) for n in ("x.mp3", "y.mp3", "z.mp3"))
    )
    serato.file("E").write_bytes(old)
    serato.write("C", "keep.mp3")
    untouched = serato.file("C").read_bytes()
    res = djapps.edit_serato_crate("Peak", [r"E:\Music\new.mp3", r"E:\Music\x.mp3", r"D:\Music\d.mp3"], [r"E:\music\Y.mp3"])
    assert serato.file("E").read_bytes() == old.replace(enc("otrk", enc("ptrk", "Music/y.mp3".encode("utf-16-be"))), b"") + enc(
        "otrk", enc("ptrk", "Music/new.mp3".encode("utf-16-be"))
    )
    assert serato.file("C").read_bytes() == untouched
    assert res["skipped"] == [r"D:\Music\d.mp3"] and res["written"] == [str(serato.file("E"))]
    backups = list((data_dir / "backups" / "serato").rglob("*.crate"))
    assert [b.read_bytes() for b in backups] == [old]


def test_an_unplugged_drive_keeps_its_removal_for_later(serato, playlist):
    _own("a.mp3", "C"), _own("b.mp3", "E")
    playlist += ["a.mp3", "b.mp3"]
    cid = _both()
    crates.remove_track(cid, _id("b.mp3"))
    serato.connected = ["C"]
    crates.sync(cid)
    assert _in_crate(cid) == {"a.mp3"}
    serato.connected = ["C", "E"]
    crates.sync(cid)
    assert serato.paths() == ["a.mp3"] and _in_crate(cid) == {"a.mp3"}


def test_new_playlist_and_serato_crate_from_a_crate(serato, playlist, monkeypatch):
    made = []
    monkeypatch.setattr(spotify, "create_playlist", lambda name: made.append(name) or REF)
    cid = crates.create("Dance / Pop")
    crates.add_track(cid, _own("a.mp3", "C"))
    crates.add_track(cid, _own("unknown.mp3"))
    crates.create_playlist(cid, "spotify")
    crates.create_playlist(cid, "serato")
    res = crates.sync(cid)
    assert made == ["Dance / Pop"] and playlist == ["a.mp3"]
    assert serato.file("C", "Dance ␛␛2f Pop").is_file() and serato.file("E", "Dance ␛␛2f Pop").is_file()
    assert djapps.serato_crates()[0]["name"] == "Dance / Pop"
    assert res["written"]["Spotify “Dance / Pop”"] == {"added": 1, "removed": 0, "left_out": 1}
    other = crates.create("dance / pop")
    with pytest.raises(ValueError, match="already has a crate"):
        crates.create_playlist(other, "serato")


def test_a_new_serato_crate_without_files_yet(serato):
    cid = crates.create("Empty")
    crates.create_playlist(cid, "serato")
    crates.sync(cid)
    crates.sync(cid)
    assert _error(cid, "serato") is None and serato.paths("Empty") == []
    crates.add_track(cid, _own("a.mp3"))
    crates.sync(cid)
    assert serato.paths("Empty") == ["a.mp3"]


def test_unlinking_a_two_way_playlist_keeps_its_tracks(serato, playlist):
    _own("a.mp3")
    playlist += ["a.mp3"]
    serato.write("E", "b.mp3")
    cid = _both()
    crates.remove_link(cid, next(l["id"] for l in crates.links(cid) if l["kind"] == "serato"))
    crates.sync(cid)
    assert _in_crate(cid) == {"a.mp3", "b.mp3"} and sorted(playlist) == ["a.mp3", "b.mp3"]


def test_a_read_only_playlist_feeds_a_two_way_one(serato, playlist):
    _own("a.mp3"), _own("b.mp3")
    playlist += ["a.mp3", "b.mp3"]
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF}, {"kind": "serato", "ref": "Peak", "name": "Peak"}])
    crates.set_two_way(cid, crates.links(cid)[1]["id"], True)
    crates.sync(cid)
    assert sorted(serato.paths()) == ["a.mp3", "b.mp3"]
    playlist.remove("a.mp3")
    crates.sync(cid)
    assert serato.paths() == ["b.mp3"] and _in_crate(cid) == {"b.mp3"}


def test_read_only_links_are_never_written(serato, playlist):
    playlist += ["a"]
    serato.write("E", "b.mp3")
    before = serato.file("E").read_bytes()
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF}, {"kind": "serato", "ref": "Peak", "name": "Peak"}])
    crates.sync(cid)
    assert playlist == ["a"] and serato.file("E").read_bytes() == before
    with pytest.raises(ValueError):
        crates.set_two_way(crates.create("rb", [{"kind": "rekordbox", "ref": "1", "name": "r"}]), crates.links(2)[0]["id"], True)


def test_merging_tracks_carries_the_sync_state(playlist):
    playlist += ["a"]
    cid = crates.create("Peak", [{"kind": "spotify", "ref": REF}])
    _two_way(cid)
    crates.sync(cid)
    link, old, new = crates.links(cid)[0]["id"], _id("a"), _own("owned.mp3")
    db.merge_tracks(new, old)
    assert sync_state.get_link_baseline(link) == {new}


def test_sync_all_reports_problems(serato, playlist):
    playlist += ["a"]
    cid = _both()
    serato.running = True
    crates.add_track(cid, _own("c.mp3"))
    res = crates.sync_all()
    assert res["crates"] == 1 and "Serato is open" in res["problems"][0]


def test_each_link_is_asked_about_once(serato, playlist):
    links = [{"kind": "spotify", "ref": REF}, {"kind": "serato", "ref": "Peak", "name": "Peak"}, {"kind": "rekordbox", "ref": "1", "name": "r"}]
    one, two = crates.create("One", links), crates.create("Two", links[:1])
    assert [(l["crate"], l["kind"]) for l in crates.undecided_links()] == [("One", "spotify"), ("One", "serato"), ("Two", "spotify")]
    crates.decide_links([l["id"] for l in crates.undecided_links(one)], True)
    crates.decide_links([l["id"] for l in crates.undecided_links(two)], False)
    assert crates.undecided_links() == []
    assert [l["two_way"] for l in crates.links(one)] == [1, 1, 0] and crates.links(two)[0]["two_way"] == 0
