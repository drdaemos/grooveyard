"""Folder import: tags per format, moved, edited and deleted files, and matching without an artist."""
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from grooveyard import audio, crates, db, library, recommend


def _wav(path: Path, seconds: float = 2.0, **frames) -> Path:
    from mutagen import id3
    from mutagen.wave import WAVE

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * int(8000 * seconds))
    if frames:
        f = WAVE(path)
        f.add_tags()
        for name, text in frames.items():
            f.tags.add(getattr(id3, name)(encoding=3, text=[text]))
        f.save()
    return path


def _mp3(path: Path, **frames) -> Path:
    """Silent MPEG-1 layer III frames (128 kbps, 44.1 kHz) behind an ID3 tag."""
    from mutagen import id3

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((b"\xff\xfb\x90\x00" + b"\0" * 413) * 80)
    tags = id3.ID3()
    for name, text in frames.items():
        tags.add(getattr(id3, name)(encoding=3, text=[text]))
    tags.save(path)
    return path


def _track(path: Path) -> dict | None:
    return db.one("SELECT t.* FROM tracks t JOIN track_files f ON f.track_id=t.id WHERE f.file_path=?", (str(path),))


def test_reads_key_and_tempo_from_mp3_and_wav_tags(tmp_path):
    music = tmp_path / "Music"
    mp3 = _mp3(music / "a.mp3", TIT2="Latch", TPE1="Disclosure", TKEY="Fm", TBPM="122")
    wav = _wav(music / "b.wav", TIT2="Glue", TPE1="Bicep", TKEY="8A", TBPM="0")

    assert library.scan_folders([str(music)])["new_files"] == 2
    a, b = _track(mp3), _track(wav)
    assert (a["artist"], a["title"], a["key"], a["bpm"]) == ("Disclosure", "Latch", "4A", 122.0)
    assert (b["artist"], b["title"], b["key"], b["bpm"]) == ("Bicep", "Glue", "8A", None)


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("Daft Punk - One More Time", ("Daft Punk", "One More Time")),
        ("01 - Daft Punk - One More Time", ("Daft Punk", "One More Time")),
        ("03. Glue", ("", "Glue")),
        ("07 Glue", ("", "Glue")),
        ("50 Cent - In Da Club", ("50 Cent", "In Da Club")),
        ("Artist - Title - Radio Edit", ("Artist", "Title - Radio Edit")),
        ("99", ("", "99")),
    ],
)
def test_untagged_files_take_names_from_the_file_name(stem, expected):
    assert library._name_from_file(stem) == expected


def test_moved_file_keeps_its_track(tmp_path):
    music = tmp_path / "Music"
    tagged = _wav(music / "in" / "x.wav", TIT2="Glue", TPE1="Bicep")
    untagged = _wav(music / "in" / "Untitled take.wav", seconds=3)
    _wav(music / "stay.wav", seconds=5, TIT2="Stay", TPE1="Other")
    library.scan_folders([str(music)])
    ids = _track(tagged)["id"], _track(untagged)["id"]

    (music / "out").mkdir()
    tagged_new, untagged_new = music / "out" / "Bicep - Glue.wav", music / "out" / untagged.name
    tagged.rename(tagged_new)
    untagged.rename(untagged_new)

    res = library.scan_folders([str(music)])
    assert (res["new_files"], res["moved_files"], res["deleted_files"]) == (0, 2, 0)
    assert (_track(tagged_new)["id"], _track(untagged_new)["id"]) == ids
    assert _track(tagged_new)["file_path"] == str(tagged_new)
    assert db.one("SELECT COUNT(*) n FROM tracks")["n"] == 3


def test_another_song_does_not_take_over_a_deleted_files_track(tmp_path):
    music = tmp_path / "Music"
    old = _wav(music / "a" / "01.wav", TIT2="Glue", TPE1="Bicep")
    library.scan_folders([str(music)])
    crate = crates.create("C")
    old_id = _track(old)["id"]
    crates.add_track(crate, old_id)
    old.unlink()
    new = _wav(music / "b" / "01.wav", TIT2="Latch", TPE1="Disclosure")

    res = library.scan_folders([str(music)])
    assert (res["new_files"], res["moved_files"], res["deleted_files"]) == (1, 0, 1)
    assert _track(new)["id"] != old_id


def test_deleted_file_is_forgotten_but_its_crate_entry_stays(tmp_path):
    music = tmp_path / "Music"
    loose = _wav(music / "loose.wav", TIT2="Loose", TPE1="A")
    crated = _wav(music / "crated.wav", TIT2="Crated", TPE1="A")
    _wav(music / "stay.wav", TIT2="Stay", TPE1="A")
    library.scan_folders([str(music)])
    crate = crates.create("C")
    crated_id = _track(crated)["id"]
    crates.add_track(crate, crated_id)
    loose.unlink()
    crated.unlink()

    assert library.scan_folders([str(music)])["deleted_files"] == 2
    assert db.one("SELECT id FROM tracks WHERE title='Loose'") is None
    assert db.one("SELECT file_path FROM tracks WHERE id=?", (crated_id,))["file_path"] is None
    assert db.one("SELECT 1 x FROM crate_tracks WHERE track_id=?", (crated_id,)) is not None


@pytest.mark.parametrize("empty_folder_left", [True, False])
def test_disconnected_folder_loses_nothing(tmp_path, empty_folder_left):
    usb, home = tmp_path / "usb", tmp_path / "home"
    f = _wav(usb / "x.wav", TIT2="Glue", TPE1="Bicep")
    _wav(home / "y.wav", TIT2="Stay", TPE1="A")
    folders = [str(usb), str(home)]
    library.scan_folders(folders)
    away = tmp_path / "unplugged"
    usb.rename(away)
    if empty_folder_left:
        usb.mkdir()
    # the same song also turns up elsewhere while the drive is away
    _wav(home / "copy.wav", TIT2="Glue", TPE1="Bicep")

    res = library.scan_folders(folders)
    assert (res["moved_files"], res["deleted_files"]) == (0, 0)
    assert _track(f)["file_path"] == str(f)


def test_tag_edits_are_read_again_once(tmp_path, monkeypatch):
    music = tmp_path / "Music"
    f = _wav(music / "x.wav", TIT2="Glue", TPE1="Bicep")
    library.scan_folders([str(music)])
    tid = _track(f)["id"]
    _wav(f, TIT2="Glue", TPE1="Bicep", TKEY="9A")
    os.utime(f, (1, 1))

    library.scan_folders([str(music)])
    assert _track(f)["id"] == tid and _track(f)["key"] == "9A"
    monkeypatch.setattr(library, "_tags", lambda p: pytest.fail("unchanged files are not read again"))
    library.scan_folders([str(music)])


def test_rekordbox_tags_win_over_file_tags(tmp_path):
    music = tmp_path / "Music"
    f = _wav(music / "x.wav", TIT2="File title", TPE1="A")
    db.upsert_track({"file_path": str(f), "rekordbox_id": "7", "title": "rekordbox title", "artist": "A"})
    library.scan_folders([str(music)])
    assert _track(f)["title"] == "rekordbox title"


def test_moved_rekordbox_file_keeps_the_new_path_while_rekordbox_lists_the_old(tmp_path):
    music = tmp_path / "Music"
    old = _wav(music / "x.wav", TIT2="Glue", TPE1="Bicep")
    tid = db.upsert_track(
        {"file_path": str(old), "rekordbox_id": "7", "title": "Glue", "artist": "Bicep", "duration_ms": 2000}
    )
    new = music / "sub" / "x.wav"
    new.parent.mkdir()
    old.rename(new)

    assert library.scan_folders([str(music)])["moved_files"] == 1
    assert _track(new)["id"] == tid and _track(new)["rekordbox_id"] == "7"
    assert library._live_copy("7", str(old))
    assert not library._live_copy("7", str(new))
    assert not library._live_copy("8", str(old))


def test_title_alone_does_not_match_an_untagged_file():
    tid = db.upsert_track({"title": "Intro", "artist": "", "file_path": "E:\\Music\\Intro.mp3", "duration_ms": 200_000})
    assert library.find_owned("The xx", "Intro") is None
    assert library.find_owned("The xx", "Intro", 128_000) is None
    assert library.find_owned("The xx", "Intro", 200_900) == tid
    assert library.find_owned("The xx", "Intro (Live)", 200_000) is None
    assert library.find_owned("", "Intro") is None


def test_owned_file_without_tempo_or_key_is_estimated(tmp_path, monkeypatch):
    asked = {}  # by file: workers analyse in parallel, in any order

    def fake_analyse(path, *, is_preview, duration_s=None, need_tempo_key=True):
        asked[Path(path).name] = asked.get(Path(path).name, []) + [need_tempo_key]
        est = {"bpm_est": 128.0, "key_est": "8A"} if need_tempo_key else {}
        return {"embedding": np.ones(4, dtype=np.float32), "descriptors": {}, **est}

    monkeypatch.setattr(audio, "analyse", fake_analyse)
    full = db.upsert_track({"title": "A", "artist": "A", "file_path": str(_wav(tmp_path / "a.wav")), "bpm": 120.0, "key": "1A"})
    bare = db.upsert_track({"title": "B", "artist": "B", "file_path": str(_wav(tmp_path / "b.wav"))})
    recommend.analyse_library()
    assert asked == {"a.wav": [False], "b.wav": [True]}

    # analysed before estimates existed: filled in without a new sound analysis
    db.connect().execute("UPDATE analysis SET bpm_est=NULL, key_est=NULL WHERE track_id=?", (bare,))
    monkeypatch.setattr(audio, "tempo_key", lambda path, duration_s=None: {"bpm_est": 99.0, "key_est": None})
    recommend.analyse_library()
    assert asked == {"a.wav": [False], "b.wav": [True]}
    assert db.one("SELECT bpm_est, key_est FROM analysis WHERE track_id=?", (bare,)) == {"bpm_est": 99.0, "key_est": None}
    assert db.one("SELECT bpm_est FROM analysis WHERE track_id=?", (full,))["bpm_est"] is None
