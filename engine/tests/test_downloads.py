import shutil
import subprocess
import threading
import time

import pytest

from grooveyard import config, crates, db, downloads, library, soulseek
from grooveyard.soulseek import RemoteFile

T = {"id": 1, "artist": "Some Artist, Guest", "title": "Night Song", "album": None, "duration_ms": 200_000, "youtube_id": None}


def track(**kw):
    return {**T, **kw}


def remote(path, user="u", bitrate=320, duration=200, size=8_000_000, free=True, queue=0, speed=100):
    return RemoteFile(user, path, size, bitrate, duration, free, queue, speed)


@pytest.mark.parametrize("path", [
    r"@@x\Some Artist - Album\01 - Some Artist - Night Song.mp3",
    r"@@x\Some Artist\Album\01 Night Song.mp3",
    r"@@x\Some Artist\Album\A1. Night Song.flac",
    r"@@x\Mixed\Some Artist - Album - 07 - Night Song.mp3",
    r"@@x\Mixed\03-some_artist-night_song.mp3",
    r"@@x\Mixed\Some Artist - Night Song (Original Mix).mp3",
    r"@@x\Mixed\Some Artist - Night Song (2011 Remaster).mp3",
    "music/Some Artist/Night Song (feat. Guest).mp3",
])
def test_paths_that_name_the_track(path):
    assert downloads.matches_path(T, path, 201)


@pytest.mark.parametrize("path", [
    r"@@x\Mixed\Some Artist - Night Song (Other DJ Remix).mp3",
    r"@@x\Mixed\Some Artist - Night Song (Instrumental).mp3",
    r"@@x\Mixed\Some Artist - Night Song - Live.mp3",
    r"@@x\Mixed\Some Artist - Night Song Two.mp3",
    r"@@x\Mixed\Someone Else - Night Song.mp3",
    r"@@x\Mixed\Night Song.mp3",
])
def test_paths_of_other_tracks_and_versions(path):
    assert not downloads.matches_path(T, path, 200)


def test_length_rules_out_and_settles_versions():
    path = r"@@x\Some Artist - Night Song.mp3"
    assert not downloads.matches_path(T, path, 260)
    assert downloads.matches_path(T, path, None)
    radio = track(title="Night Song - Radio Edit")
    assert downloads.matches_path(radio, path, 200)
    assert not downloads.matches_path(radio, path, None)
    assert downloads.matches_path(track(title="Night Song (DJ X Remix)"), r"a\Some Artist - Night Song (DJ X Remix).mp3", 200)


def test_rank_prefers_the_standard_then_free_slots():
    p = r"x\Some Artist - Night Song"
    files = [
        remote(p + ".mp3", "low", bitrate=192),
        remote(p + ".mp3", "tiny", bitrate=128),
        remote(p + ".mp3", "busy", free=False, queue=9),
        remote(p + ".mp3", "good"),
        remote(p + ".flac", "good", bitrate=900),
        remote(p + ".exe", "bad"),
        remote(p + ".mp3", "sized", bitrate=None, duration=200, size=8_100_000, speed=1),
    ]
    assert [f.username for f in downloads.rank(T, files)] == ["good", "sized", "busy", "low"]
    assert [f.username for f in downloads.rank(T, files, standard_only=True)] == ["good", "sized", "busy"]


def test_queries_hold_only_certain_words():
    assert downloads.queries(track(artist="Beyoncé feat. X", title="Don't Stop (Radio Edit)")) == ["beyoncé don t stop", "beyonce don t stop", "don t stop"]
    assert downloads.queries(track(title="Night Song (DJ X Remix)")) == ["some artist night song dj x"]


# ---------- the whole path with fake sources ----------
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def tone(path, seconds=6, bitrate="320k"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"anoisesrc=d={seconds}", "-b:a", bitrate, str(path)], check=True)
    return path


@pytest.fixture
def crate(tmp_path):
    s = config.Settings.load()
    s.music_folders = [str(tmp_path / "music")]
    s.use_rekordbox = False
    s.save()
    cid = crates.create("c", [])
    tid = db.upsert_track({"title": 'What? "Yes"', "artist": "AC/DC", "duration_ms": 6000})
    crates.add_track(cid, tid)
    return cid, tid


def finish(tid):
    for _ in range(200):
        if tid not in downloads._live:
            return downloads.states([tid]).get(tid)
        time.sleep(0.05)
    raise AssertionError("still running")


def sources(monkeypatch, **made):
    """Sources that yield the given files, or raise the given error."""
    def source(what):
        def run(t, upgrade, progress, cancel):
            if isinstance(what, Exception):
                raise what
            yield from what
        return run

    monkeypatch.setattr(downloads, "SOURCES", [(k, source(v)) for k, v in made.items()])
    monkeypatch.setattr(soulseek, "configured", lambda: True)
    monkeypatch.setattr(soulseek, "reset", lambda: None)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp3", "flac", "wav", "aiff", "m4a"])
def test_file_is_tagged_named_and_attached(crate, tmp_path, monkeypatch, ext):
    cid, tid = crate
    sources(monkeypatch, Soulseek=[tone(tmp_path / f"x.{ext}")])
    assert downloads.start(downloads.missing(cid)) == 1
    assert finish(tid)["status"] == "done"
    path = tmp_path / "music" / "Grooveyard" / f"AC DC - What Yes.{ext}"
    assert db.one("SELECT file_path FROM tracks WHERE id=?", (tid,))["file_path"] == str(path)
    tags = library._tags(path)
    assert (tags["artist"], tags["title"]) == ("AC/DC", 'What? "Yes"')
    assert downloads.missing(cid) == []
    result = library.import_library()  # the folder scan leaves it as it is
    assert (result["new_files"], result["deleted_files"], result["pruned"]) == (0, 0, 0)


@needs_ffmpeg
def test_wrong_length_moves_on_to_the_next_source(crate, tmp_path, monkeypatch):
    _, tid = crate
    sources(monkeypatch, Soulseek=[tone(tmp_path / "long.mp3", 20)], YouTube=[tone(tmp_path / "ok.m4a", 6, "256k")])
    downloads.start([tid])
    assert finish(tid)["source"] == "YouTube"
    assert not (tmp_path / "long.mp3").exists()
    assert db.files_for_track(tid)[0]["quality_status"] == "low"


@needs_ffmpeg
def test_better_copy_becomes_primary_and_the_old_file_stays(crate, tmp_path, monkeypatch):
    _, tid = crate
    old = tone(tmp_path / "old.mp3", 6, "128k")
    db.attach_file(tid, str(old), bitrate=128)
    sources(monkeypatch, Soulseek=[tone(tmp_path / "still_low.mp3", 6, "192k"), tone(tmp_path / "new.mp3")])
    assert downloads.start([tid]) == 1
    assert finish(tid)["status"] == "done"
    assert db.one("SELECT bitrate FROM tracks WHERE id=?", (tid,))["bitrate"] == 320
    assert old.exists() and len(db.files_for_track(tid)) == 2
    assert downloads.start([tid]) == 0  # already meets the standard


def test_failure_says_what_each_source_answered(crate, monkeypatch):
    _, tid = crate
    sources(monkeypatch, Soulseek=soulseek.SoulseekError("no connection"), YouTube=downloads.DownloadError("not found"))
    downloads.start([tid])
    assert finish(tid) == {"status": "failed", "progress": 1.0, "message": None, "source": None, "error": "Soulseek: no connection. YouTube: not found"}


@needs_ffmpeg
def test_a_folder_that_cannot_be_written_stops_with_a_reason(crate, tmp_path, monkeypatch):
    _, tid = crate
    (tmp_path / "music").write_text("a file where the folder should be")
    sources(monkeypatch, Soulseek=[tone(tmp_path / "x.mp3")])
    downloads.start([tid])
    assert "Could not save the file" in finish(tid)["error"]


def test_stop_clears_the_download(crate, monkeypatch):
    _, tid = crate
    begun = threading.Event()

    def slow(t, upgrade, progress, cancel):
        begun.set()
        cancel.wait(5)
        raise soulseek.Cancelled
        yield

    monkeypatch.setattr(downloads, "SOURCES", [("YouTube", slow)])
    downloads.start([tid])
    assert begun.wait(5)
    assert downloads.states([tid])[tid]["status"] == "running"
    downloads.cancel([tid])
    assert finish(tid) is None


def test_youtube_search_takes_the_right_version(monkeypatch):
    import ytmusicapi

    class YT:
        def search(self, q, filter, limit):
            hit = lambda vid, title, s: {"videoId": vid, "title": title, "artists": [{"name": "Some Artist"}], "duration_seconds": s}  # noqa: E731
            return [hit("live", "Night Song (Live)", 200), hit("long", "Night Song", 420), hit("good", "Night Song", 201)] if filter == "songs" else []

    monkeypatch.setattr(ytmusicapi, "YTMusic", YT)
    assert downloads._youtube_ids(T) == ["good"]


def test_api_downloads_and_settings(crate, monkeypatch, tmp_path):
    from test_api import _client

    cid, tid = crate
    sources(monkeypatch, YouTube=downloads.DownloadError("not found"))
    c = _client(monkeypatch)
    assert c.post(f"/crates/{cid}/download").json() == {"queued": 1}
    finish(tid)
    t = c.get(f"/crates/{cid}").json()["tracks"][0]
    assert t["download"]["error"] == "YouTube: not found" and t["quality"] is None
    assert c.put("/settings", json={"download_folder": "relative"}).status_code == 400
    assert c.put("/settings", json={"download_folder": str(tmp_path / "dl"), "soulseek_open_port": True}).status_code == 200
    s = c.get("/status").json()
    assert s["download_folder"] == str(tmp_path / "dl") and s["settings"]["soulseek_open_port"] is True
    assert c.post("/tracks/999/download").status_code == 400
