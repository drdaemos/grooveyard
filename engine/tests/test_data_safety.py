"""Failures must not cost the owner data: disconnected drives, sources that are down, lost previews."""
import ntpath
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import requests

from grooveyard import audio, crates, db, djapps, recommend, spotify
from grooveyard.sources import Candidate, LastFm, Source


def _vec(seed):
    v = np.random.default_rng(seed).normal(size=1280).astype(np.float32)
    return v / np.linalg.norm(v)


def _http_error(status):
    r = requests.Response()
    r.status_code = status
    return requests.HTTPError(str(status), response=r)


def _in_crate(cid):
    return {r["track_id"] for r in db.rows("SELECT track_id FROM crate_tracks WHERE crate_id=?", (cid,))}


# ---------- Serato ----------
@pytest.fixture
def serato(tmp_path, monkeypatch):
    """Two Serato drives, C: and E:, with files that count as present while their drive is connected."""
    roots = {d: tmp_path / d / "_Serato_" for d in "CEF"}
    connected = ["C", "E"]
    monkeypatch.setattr(djapps, "serato_roots", lambda: [roots[d] for d in connected])
    monkeypatch.setattr(djapps, "_root_drive", lambda root: f"{root.parent.name}:")
    monkeypatch.setattr(djapps, "norm_path", lambda p: p.replace("/", "\\"))
    monkeypatch.setattr(djapps, "_tags", lambda p: {"title": str(p).rsplit("\\", 1)[-1], "artist": "A"})
    for name in ("splitdrive", "normcase"):  # Windows paths, also when the tests run elsewhere
        monkeypatch.setattr(djapps.os.path, name, getattr(ntpath, name))
    real_exists = djapps.os.path.exists
    gone: set[str] = set()
    monkeypatch.setattr(
        djapps.os.path, "exists",
        lambda p: str(p)[0] in connected and str(p) not in gone if str(p)[1:2] == ":" else real_exists(p),
    )

    def write(drive, *names):
        f = roots[drive] / "Subcrates" / "Peak.crate"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(djapps.encode_serato_crate([f"Music/{n}" for n in names]))
        return f

    write.connected, write.gone, write.roots = connected, gone, roots
    return write


def _serato_crate():
    cid = crates.create("Peak", [{"kind": "serato", "ref": "Peak", "name": "Peak"}])
    crates.sync(cid)
    return cid


def test_unplugged_drive_keeps_its_tracks(serato):
    serato("C", "a.mp3", "b.mp3")
    serato("E", "c.mp3", "d.mp3")
    cid = _serato_crate()
    everything = _in_crate(cid)
    assert len(everything) == 4

    serato.connected.remove("E")
    serato("C", "a.mp3")  # removed in Serato while E: is away
    crates.sync(cid)
    b = db.one("SELECT id FROM tracks WHERE title='b.mp3'")["id"]
    assert _in_crate(cid) == everything - {b}
    assert "E: not connected: tracks kept from the last sync: 2" in crates.links(cid)[0]["error"]

    serato.connected.append("E")
    serato("E", "c.mp3")
    crates.sync(cid)
    assert len(_in_crate(cid)) == 2  # real removals still arrive
    assert crates.links(cid)[0]["error"] is None


def test_crate_only_on_the_unplugged_drive_reports_an_error(serato):
    serato("E", "a.mp3")
    cid = _serato_crate()
    serato.connected.remove("E")
    res = crates.sync(cid)
    assert res["links"]["Peak"].startswith("error")
    assert len(_in_crate(cid)) == 1


def test_crate_emptied_in_serato_empties_and_unreadable_file_does_not(serato):
    f = serato("E", "a.mp3")
    cid = _serato_crate()
    f.write_bytes(b"")
    crates.sync(cid)
    assert len(_in_crate(cid)) == 1 and "unreadable" in crates.links(cid)[0]["error"]
    serato("E")
    crates.sync(cid)
    assert _in_crate(cid) == set()


def test_drive_that_changed_its_letter_does_not_duplicate_tracks(serato):
    serato("E", "a.mp3")
    cid = _serato_crate()
    serato.connected[:] = ["C", "F"]
    serato("F", "a.mp3")
    crates.sync(cid)
    assert [r["file_path"] for r in db.rows("SELECT t.file_path FROM tracks t JOIN crate_tracks c ON c.track_id=t.id")] == [r"F:\Music\a.mp3"]


def test_write_back_keeps_entries_whose_files_are_missing(serato):
    serato("E", "a.mp3", "lost.mp3", "b.mp3")
    serato.gone.add(r"E:\Music\lost.mp3")
    cid = _serato_crate()
    assert len(_in_crate(cid)) == 2
    assert "file is missing: 1" in crates.links(cid)[0]["error"]
    crates.remove_track(cid, db.one("SELECT id FROM tracks WHERE title='b.mp3'")["id"])
    res = crates.push_djapp_links(cid)
    assert not res["errors"]
    assert djapps.serato_paths("Peak") == [r"E:\Music\a.mp3", r"E:\Music\lost.mp3"]


# ---------- recommendations ----------
class Down(Source):
    name = "down"

    def for_seed(self, seed):
        raise requests.ConnectionError("offline")


class Up(Source):
    name = "up"

    def for_seed(self, seed):
        return [Candidate("New", "Song", self.name, preview_url="https://p.example/new.mp3")]


@pytest.fixture
def crate(monkeypatch):
    """A crate with one analysed track and one earlier suggestion."""
    a, old = (db.upsert_track({"title": t, "artist": "A", "spotify_uri": f"spotify:track:{t}"}) for t in ("a", "old"))
    conn = db.connect()
    conn.execute("INSERT INTO analysis (track_id, embedding, analysed_at) VALUES (?, ?, 0)", (a, _vec(1).tobytes()))
    cid = crates.create("Peak")
    crates.add_track(cid, a)
    conn.execute(
        "INSERT INTO recommendations (crate_id, track_id, scope, score, created_at) VALUES (?, ?, 'outside', 0.5, 0)", (cid, old)
    )
    monkeypatch.setattr(audio, "analyse", lambda *a, **k: {"embedding": _vec(2)})
    return cid


def _suggested(cid):
    return [r["title"] for r in db.rows("SELECT t.title FROM recommendations r JOIN tracks t ON t.id=r.track_id WHERE crate_id=?", (cid,))]


@pytest.mark.parametrize("explore", [False, True])
def test_all_sources_failing_keeps_the_old_suggestions(crate, monkeypatch, explore):
    seed = next(iter(_in_crate(crate))) if explore else 0
    db.connect().execute("UPDATE recommendations SET seed_id=?", (seed,))
    monkeypatch.setattr(recommend, "all_sources", lambda: [Down(), Source()])
    with pytest.raises(RuntimeError, match="earlier suggestions were kept.*down"):
        recommend.recommend(crate, seed)
    assert _suggested(crate) == ["old"]


def test_one_source_failing_is_reported(crate, monkeypatch):
    monkeypatch.setattr(recommend, "all_sources", lambda: [Down(), Up()])
    monkeypatch.setattr(audio, "preview_file", lambda url: Path("x.mp3"))
    assert recommend.recommend(crate)["failed_sources"] == ["down"]
    assert _suggested(crate) == ["Song"]


def test_no_preview_downloading_keeps_the_old_suggestions(crate, monkeypatch):
    monkeypatch.setattr(recommend, "all_sources", lambda: [Up()])

    def offline(url):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(audio, "preview_file", offline)
    with pytest.raises(RuntimeError, match="earlier suggestions were kept"):
        recommend.recommend(crate)
    assert _suggested(crate) == ["old"]
    # the next run tries the same track again
    monkeypatch.setattr(audio, "preview_file", lambda url: Path("x.mp3"))
    recommend.recommend(crate)
    assert _suggested(crate) == ["Song"]


def test_a_source_failing_for_some_seeds_still_counts(monkeypatch):
    from grooveyard.sources import Seed

    src = LastFm()
    monkeypatch.setattr(src, "for_seed", lambda s: [Candidate("A", "B", "x")] if s.track_id else 1 / 0)
    assert len(src.for_crate({}, [Seed(0, "", ""), Seed(1, "", "")])) == 1
    with pytest.raises(ZeroDivisionError):
        src.for_crate({}, [Seed(0, "", "")])


# ---------- previews ----------
def _outside(preview_url=None):
    return db.upsert_track({"title": "T", "artist": "A", "preview_url": preview_url})


def test_track_without_a_preview_is_retried_after_a_day(monkeypatch):
    tid = _outside()
    calls = []
    monkeypatch.setattr(recommend, "_deezer_preview", lambda *a: calls.append(1))
    recommend.ensure_analysis([tid])
    recommend.ensure_analysis([tid])
    assert len(calls) == 1
    db.connect().execute("UPDATE analysis SET analysed_at=?", (time.time() - 2 * 86400,))
    recommend.ensure_analysis([tid])
    assert len(calls) == 2


def test_expired_preview_address_is_replaced(monkeypatch):
    tid = _outside("https://p.example/old.mp3")

    def download(url):
        if "old" in url:
            raise _http_error(403)
        return Path("new.mp3")

    monkeypatch.setattr(audio, "preview_file", download)
    monkeypatch.setattr(recommend, "_deezer_preview", lambda *a: "https://p.example/new.mp3")
    assert recommend.fetch_preview(db.one("SELECT * FROM tracks WHERE id=?", (tid,))) == Path("new.mp3")
    assert db.one("SELECT preview_url FROM tracks WHERE id=?", (tid,))["preview_url"].endswith("new.mp3")


class _Reply:
    def __init__(self, body=None, status=200, text=""):
        self.body, self.status_code, self.text = body, status, text

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise _http_error(self.status_code)


def test_failed_lookups_are_not_remembered(monkeypatch):
    replies = [_Reply({"error": {"code": 4, "message": "Quota limit exceeded"}}), _Reply({}, 503)]
    monkeypatch.setattr(recommend._http, "get", lambda *a, **k: replies.pop(0))
    for _ in range(2):
        with pytest.raises(requests.RequestException):
            recommend._deezer_preview("A", "T")
    replies.append(_Reply({"data": [{"preview": "u", "artist": {"name": "A"}, "title": "T"}]}))
    assert recommend._deezer_preview("A", "T") == "u"

    monkeypatch.setattr(spotify._http, "get", lambda *a, **k: _Reply(status=429))
    assert spotify.track_preview("spotify:track:x") is None
    assert db.cache_get("spotify:preview:spotify:track:x", 1e9) is None


# ---------- backup ----------
def test_backup_is_daily_rotates_and_skips_an_emptied_database(data_dir):
    import os

    folder = data_dir / "backups"
    assert db.backup() is None  # nothing to copy yet
    cid = crates.create("Peak")
    first = db.backup()
    assert first.parent == folder
    with closing(sqlite3.connect(first)) as copy:
        assert copy.execute("SELECT name FROM crates").fetchall() == [("Peak",)]
    assert db.backup() is None  # one a day

    first.unlink()
    for day in range(1, 7):
        f = folder / f"grooveyard-2026010{day}-000000.db"
        f.write_bytes(b"x")
        os.utime(f, (day, day))
    newest = db.backup()
    names = [f.name for f in sorted(folder.iterdir())]
    assert len(names) == db.BACKUP_KEEP and names[-1] == newest.name and "grooveyard-20260102-000000.db" not in names

    crates.delete(cid)
    os.utime(newest, (0, 0))
    assert db.backup() is None
    assert len(list(folder.iterdir())) == db.BACKUP_KEEP


def test_starting_the_app_survives_a_failed_backup(monkeypatch):
    from fastapi.testclient import TestClient

    from grooveyard import api

    monkeypatch.setattr(db, "backup", lambda: 1 / 0)
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"ok": True}
