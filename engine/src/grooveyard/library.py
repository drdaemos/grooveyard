"""Library: rekordbox collection (read-only) plus files found in the music folders."""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from pathlib import Path

from . import config, db
from .music import artists_of, to_camelot, version_key

log = logging.getLogger(__name__)
AUDIO_EXT = {".mp3", ".wav", ".flac", ".aiff", ".aif", ".m4a", ".ogg", ".opus", ".alac"}
# rekordbox cue Kind -> hot cue slot (A=0 ... H=7); Kind 0 is a memory cue
_HOT_SLOT = {1: 0, 2: 1, 3: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7}

Progress = Callable[[float, str], None]


def norm_path(p: str) -> str:
    return os.path.normpath(p)


def import_rekordbox(progress: Progress = lambda f, m: None) -> dict:
    """Read tracks, cues and My Tags from rekordbox. Never writes to rekordbox."""
    from pyrekordbox import MasterDatabase

    rb = MasterDatabase()
    try:
        contents = [c for c in rb.get_content() if c.FolderPath and not c.FolderPath.startswith(("http", "spotify", "soundcloud", "tidal", "beatport"))]
        conn = db.connect()
        n = 0
        for i, c in enumerate(contents):
            path = norm_path(c.FolderPath)
            with db.tx(conn):
                moved = _live_copy(str(c.ID), path)
                tid = db.upsert_track(
                    {
                        "rekordbox_id": str(c.ID),
                        "file_path": None if moved else path,
                        "title": c.Title or Path(c.FolderPath).stem,
                        "artist": c.ArtistName or "",
                        "album": c.AlbumName,
                        "genre": c.GenreName,
                        "label": c.LabelName,
                        "year": c.ReleaseYear or None,
                        "comment": c.Commnt or None,
                        "rating": c.Rating or None,
                        "bpm": (c.BPM or 0) / 100 or None,
                        "key": to_camelot(c.KeyName),
                        "duration_ms": (c.Length or 0) * 1000 or None,
                        "bitrate": None if moved else c.BitRate or None,
                    },
                    conn,
                )
                conn.execute("DELETE FROM cues WHERE track_id=? AND source='rekordbox'", (tid,))
                for cue in c.Cues or []:
                    loop = (cue.OutMsec or -1) > 0
                    conn.execute(
                        "INSERT INTO cues (track_id, kind, slot, start_ms, end_ms, name, color, source)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, 'rekordbox')",
                        (
                            tid,
                            "loop" if loop else ("memory" if cue.Kind == 0 else "hot"),
                            _HOT_SLOT.get(cue.Kind),
                            cue.InMsec,
                            cue.OutMsec if loop else None,
                            cue.Comment or None,
                            str(cue.ColorTableIndex) if cue.ColorTableIndex is not None else None,
                        ),
                    )
                conn.execute("DELETE FROM track_tags WHERE track_id=? AND source='rekordbox'", (tid,))
                for tag in c.MyTagNames or []:
                    conn.execute(
                        "INSERT OR IGNORE INTO track_tags (track_id, tag, source) VALUES (?, ?, 'rekordbox')",
                        (tid, tag),
                    )
            n += 1
            if i % 100 == 0:
                progress(i / max(len(contents), 1), f"rekordbox: {i}/{len(contents)}")
        return {"rekordbox_tracks": n}
    finally:
        rb.close()


def _live_copy(rekordbox_id: str, path: str) -> bool:
    """True when rekordbox still points at a path that is gone, but the folder scan found where the
    file went. The new path then stays."""
    if os.path.exists(path):
        return False
    rows = db.rows("SELECT file_path FROM track_files WHERE rekordbox_id=?", (rekordbox_id,))
    return any(r["file_path"] != path and os.path.exists(r["file_path"]) for r in rows)


def default_folders() -> list[str]:
    """Per drive, the deepest folder holding all of rekordbox's files, e.g. E:\\Music and F:\\.
    Drives with only a handful of tracks (bundled demos, samples) are left out."""
    by_drive: dict[str, list[str]] = {}
    for r in db.rows(
        "SELECT file_path FROM track_files WHERE rekordbox_id IS NOT NULL"
        " UNION SELECT file_path FROM tracks WHERE file_path IS NOT NULL AND rekordbox_id IS NOT NULL"
    ):
        by_drive.setdefault(os.path.splitdrive(r["file_path"])[0].upper(), []).append(os.path.dirname(r["file_path"]))
    total = sum(len(d) for d in by_drive.values())
    return sorted(
        os.path.commonpath(dirs) for dirs in by_drive.values() if len(dirs) >= max(20, total * 0.01)
    )


def prune_outside(folders: list[str]) -> int:
    """Forget folder-scanned files that are no longer under the music folders (unless in a crate)."""
    roots = [os.path.normcase(os.path.join(f, "")) for f in folders]
    in_crate = {r["track_id"] for r in db.rows("SELECT DISTINCT track_id FROM crate_tracks")}
    stale_files = [
        r for r in db.rows("SELECT id, track_id, file_path FROM track_files WHERE rekordbox_id IS NULL")
        if r["track_id"] not in in_crate
        and not any(os.path.normcase(r["file_path"]).startswith(root) for root in roots)
    ]
    affected_tracks = {r["track_id"] for r in stale_files}
    with db.tx() as conn:
        if stale_files:
            conn.executemany("DELETE FROM track_files WHERE id=?", [(r["id"],) for r in stale_files])
        for tid in affected_tracks:
            remaining = conn.execute("SELECT 1 FROM track_files WHERE track_id=? LIMIT 1", (tid,)).fetchone()
            if remaining:
                db._elect_primary_file(tid, conn)
            else:
                conn.execute("DELETE FROM tracks WHERE id=?", (tid,))
        orphan_tracks = [
            r["id"] for r in conn.execute(
                "SELECT id, file_path FROM tracks WHERE file_path IS NOT NULL AND rekordbox_id IS NULL"
                " AND id NOT IN (SELECT track_id FROM crate_tracks)"
                " AND id NOT IN (SELECT track_id FROM track_files)"
            ).fetchall()
            if not any(os.path.normcase(r["file_path"]).startswith(root) for root in roots)
        ]
        if orphan_tracks:
            conn.executemany("DELETE FROM tracks WHERE id=?", [(tid,) for tid in orphan_tracks])
    return len(stale_files) + len(orphan_tracks)


_ID3_FRAMES = {
    "title": "TIT2", "artist": "TPE1", "album": "TALB", "genre": "TCON", "date": "TDRC", "bpm": "TBPM", "initialkey": "TKEY",
}
_TRACK_NUMBER = re.compile(r"^(?:\d{1,3}\s*[.\-_]|0\d\s)\s*(?=\S)")
DURATION_SLACK_MS = 1500  # rekordbox keeps whole seconds


def _open_tags(path: Path):
    import mutagen
    from mutagen.easyid3 import EasyID3
    from mutagen.easymp4 import EasyMP4Tags

    # Neither format's easy tags know the key by default.
    if "initialkey" not in EasyID3.valid_keys:
        EasyID3.RegisterTextKey("initialkey", "TKEY")
    if "initialkey" not in EasyMP4Tags.Get:
        EasyMP4Tags.RegisterFreeformKey("initialkey", "initialkey")
    try:
        return mutagen.File(path, easy=True)
    except Exception:  # noqa: BLE001  unreadable tags
        return None


def _name_from_file(stem: str) -> tuple[str, str]:
    """(artist, title) from a file name such as '01 - Artist - Title'."""
    name = _TRACK_NUMBER.sub("", stem).strip() or stem
    artist, dash, title = name.partition(" - ")
    return (artist.strip(), title.strip()) if dash and artist.strip() and title.strip() else ("", name)


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", ".")) or None
    except ValueError:
        return None


def _tags(path: Path) -> dict:
    from mutagen.id3 import ID3

    f = _open_tags(path)
    tags = f.tags if f is not None else None

    def get(name: str) -> str:
        if tags is None:
            return ""
        if isinstance(tags, ID3):  # WAV and AIFF have no easy tags
            values = getattr(tags.get(_ID3_FRAMES[name]), "text", None)
        else:
            values = tags.get(name)
        return str(values[0]).strip() if values else ""

    info = getattr(f, "info", None)
    title, artist = get("title"), get("artist")
    if not title:
        file_artist, title = _name_from_file(path.stem)
        artist = artist or file_artist
    year = get("date")[:4]
    return {
        "title": title,
        "artist": artist,
        "album": get("album") or None,
        "genre": get("genre") or None,
        "year": int(year) if year.isdigit() else None,
        "bpm": _number(get("bpm")),
        "key": to_camelot(get("initialkey") or (get("key") if not isinstance(tags, ID3) else "")),
        "duration_ms": int(info.length * 1000) if info and getattr(info, "length", None) else None,
        "bitrate": round(info.bitrate / 1000) if info and getattr(info, "bitrate", None) else None,
    }


def _norm(path: str) -> str:
    return os.path.normcase(path)


def _gone_files(found: dict[str, Path], folders: list[str]) -> list[dict]:
    """Known files that are really gone. A folder with no audio at all, or a missing drive, counts as
    disconnected, and its files are left alone."""
    all_roots = [_norm(os.path.join(f, "")) for f in folders]
    live_roots = [r for r in all_roots if any(p.startswith(r) for p in found)]
    gone = []
    for r in db.rows(
        "SELECT f.id, f.track_id, f.file_path, f.rekordbox_id, t.artist, t.title, t.version_key, t.duration_ms,"
        " (SELECT MAX(x.rekordbox_id) FROM track_files x WHERE x.track_id=f.track_id) AS track_rekordbox_id"
        " FROM track_files f JOIN tracks t ON t.id=f.track_id"
    ):
        p = _norm(r["file_path"])
        if p in found or os.path.exists(r["file_path"]):
            continue
        if any(p.startswith(root) for root in all_roots):
            online = any(p.startswith(root) for root in live_roots)
        else:
            online = os.path.exists(os.path.join(os.path.splitdrive(r["file_path"])[0], os.sep))
        if online:
            gone.append(r)
    return gone


def _moved_from(path: Path, tags: dict, gone: list[dict]) -> dict | None:
    """The gone file that `path` is a moved or renamed copy of, if there is one."""
    if not tags["duration_ms"]:
        return None
    name = _norm(path.name)
    key = version_key(tags["artist"], tags["title"])
    best = None
    for g in gone:
        if not g["duration_ms"] or abs(g["duration_ms"] - tags["duration_ms"]) > DURATION_SLACK_MS:
            continue
        same_name = _norm(os.path.basename(g["file_path"])) == name
        same_track = g["version_key"] == key
        if same_track and same_name:
            return g
        if (same_track and artists_of(tags["artist"])) or (same_name and not artists_of(g["artist"])):
            best = best or g
    return best


def _forget_file(row: dict, conn) -> None:
    """Drop a gone file. Its track stays, as not owned, while a crate or a decision refers to it."""
    conn.execute("DELETE FROM track_files WHERE id=?", (row["id"],))
    if conn.execute("SELECT 1 FROM track_files WHERE track_id=?", (row["track_id"],)).fetchone():
        db._elect_primary_file(row["track_id"], conn)
    elif conn.execute(
        "SELECT 1 FROM crate_tracks WHERE track_id=:t UNION SELECT 1 FROM decisions WHERE track_id=:t"
        " UNION SELECT 1 FROM crate_link_tracks WHERE track_id=:t",
        {"t": row["track_id"]},
    ).fetchone():
        db._elect_primary_file(row["track_id"], conn, clear_if_empty=True)
    else:
        conn.execute("DELETE FROM tracks WHERE id=?", (row["track_id"],))


def scan_folders(folders: list[str], progress: Progress = lambda f, m: None) -> dict:
    """Add new audio files, follow moved ones, read edited tags again and forget deleted files.

    rekordbox stays the authority for its own tracks: their tags are not read here, and they are not
    forgotten while rekordbox lists them.
    """
    found: dict[str, Path] = {}
    for folder in folders:
        for root, _, files in os.walk(folder):
            for name in files:
                p = Path(root) / name
                if p.suffix.lower() in AUDIO_EXT:
                    found.setdefault(_norm(norm_path(str(p))), p)
    known = {
        _norm(r["file_path"]): r
        for r in db.rows(
            "SELECT f.file_path, f.tags_mtime,"
            " (SELECT MAX(x.rekordbox_id) FROM track_files x WHERE x.track_id=f.track_id) AS track_rekordbox_id FROM track_files f"
        )
    }
    known_tracks = {_norm(r["file_path"]) for r in db.rows("SELECT file_path FROM tracks WHERE file_path IS NOT NULL")}
    new, edited = [], []
    for key, p in found.items():
        row = known.get(key)
        if row is None:
            if key not in known_tracks:
                new.append(p)
        elif not row["track_rekordbox_id"]:
            mtime = _mtime(p)
            if mtime is not None and row["tags_mtime"] != mtime:
                edited.append((p, row["file_path"]))

    gone = _gone_files(found, folders)
    conn = db.connect()
    moved = 0
    total = max(len(new) + len(edited), 1)
    for i, p in enumerate(new):
        path, tags = norm_path(str(p)), _tags(p)
        old = _moved_from(p, tags, gone)
        with db.tx(conn):
            if old:
                gone.remove(old)
                moved += 1
                db.replace_track_file(
                    old["track_id"], path, bitrate=tags["bitrate"], rekordbox_id=old["rekordbox_id"],
                    old_file_path=old["file_path"], conn=conn,
                )
                if not old["track_rekordbox_id"]:
                    db.upsert_track({"file_path": path, **tags}, conn)
            else:
                db.upsert_track({"file_path": path, **tags}, conn)
            _stamp(path, p, conn)
        if i % 50 == 0:
            progress(i / total, f"folders: {i}/{len(new)} new files")
    for i, (p, path) in enumerate(edited):
        tags = _tags(p)
        with db.tx(conn):
            db.upsert_track({"file_path": path, **tags}, conn)
            _stamp(path, p, conn)
        if i % 50 == 0:
            progress((len(new) + i) / total, f"folders: reading tags again {i}/{len(edited)}")
    forgotten = [g for g in gone if not g["rekordbox_id"]]
    with db.tx(conn):
        for g in forgotten:
            _forget_file(g, conn)
    return {"new_files": len(new) - moved, "moved_files": moved, "deleted_files": len(forgotten)}


def _mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except OSError:
        return None


def _stamp(path: str, p: Path, conn) -> None:
    conn.execute("UPDATE track_files SET tags_mtime=? WHERE file_path=?", (_mtime(p), path))


def _with_downloads(folders: list[str]) -> list[str]:
    """The music folders plus the download folder, when that one lies elsewhere."""
    from . import downloads

    own = str(downloads.folder())
    inside = any(_norm(os.path.join(own, "")).startswith(_norm(os.path.join(f, ""))) for f in folders)
    return folders if inside or not os.path.isdir(own) else [*folders, own]


def import_library(progress: Progress = lambda f, m: None) -> dict:
    settings = config.Settings.load()
    result: dict = {}
    if settings.use_rekordbox:
        try:
            result.update(import_rekordbox(lambda f, m: progress(f * 0.7, m)))
        except Exception as e:  # noqa: BLE001  rekordbox absent or locked
            log.warning("rekordbox import failed: %s", e)
            result["rekordbox_error"] = str(e)
    if not settings.music_folders:
        settings.music_folders = default_folders()
        settings.save()
    # Scan first, so a file moved into a new music folder keeps its track before pruning.
    folders = _with_downloads(settings.music_folders)
    result.update(scan_folders(folders, lambda f, m: progress(0.7 + f * 0.3, m)))
    result["pruned"] = prune_outside(folders)
    result["folders"] = settings.music_folders
    result["owned"] = db.one("SELECT COUNT(*) n FROM tracks WHERE file_path IS NOT NULL")["n"]
    return result


def _same_untagged(artist: str, duration_ms: int | None, row: dict) -> bool:
    """With no artist on one side, an equal title counts only when the durations agree too."""
    if artists_of(artist) and artists_of(row["artist"]):
        return False
    return bool(duration_ms and row["duration_ms"] and abs(duration_ms - row["duration_ms"]) <= DURATION_SLACK_MS)


def _pick_best_candidate(candidates: list[dict], duration_ms: int | None) -> int | None:
    if not candidates:
        return None
    if duration_ms:
        candidates.sort(key=lambda c: abs((c["duration_ms"] or 0) - duration_ms))
    return int(candidates[0]["id"])


def find_owned_composition(artist: str, title: str, duration_ms: int | None = None, *, conn=None) -> int | None:
    """Owned track that is the same song (composition-level, ignoring version)."""
    from .music import base_title, composition_key, same_song

    bt = base_title(title)
    if not bt:
        return None
    conn = conn or db.connect()
    ck = composition_key(artist, title)
    candidates = [
        dict(r) for r in conn.execute(
            "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND composition_key=?",
            (ck,),
        ).fetchall()
    ]
    if not artists_of(artist):
        candidates = []  # an empty artist on both sides is not a match by itself
    if not candidates:
        pool = [
            dict(r) for r in conn.execute(
                "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND composition_key LIKE ?",
                (f"%|{bt}",),
            ).fetchall()
        ]
        candidates = [
            c for c in pool if same_song(artist, title, c["artist"], c["title"]) or _same_untagged(artist, duration_ms, c)
        ]
    return _pick_best_candidate(candidates, duration_ms)


def find_owned(
    artist: str,
    title: str,
    duration_ms: int | None = None,
    *,
    exact_version: bool = True,
    conn=None,
) -> int | None:
    """Owned track matching artist and title, preferring the closest duration.

    When exact_version=True (default), matches the musical version (Original vs Remix/Dub/
    Extended/Radio/Acoustic/Live/Instrumental/Acapella) while treating packaging noise like
    Remaster/Explicit/Clean as Original.
    """
    from .music import base_title, composition_key, parse_version, same_version, version_key

    if not exact_version:
        return find_owned_composition(artist, title, duration_ms, conn=conn)
    bt = base_title(title)
    if not bt:
        return None
    conn = conn or db.connect()
    vk = version_key(artist, title)
    candidates = [
        dict(r) for r in conn.execute(
            "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND version_key=?",
            (vk,),
        ).fetchall()
    ]
    if not artists_of(artist):
        candidates = []  # an empty artist on both sides is not a match by itself
    if not candidates:
        ck = composition_key(artist, title)
        pool = [
            dict(r) for r in conn.execute(
                "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND composition_key=?",
                (ck,),
            ).fetchall()
        ]
        candidates = [c for c in pool if same_version(artist, title, c["artist"], c["title"])]
    if not candidates:
        pool = [
            dict(r) for r in conn.execute(
                "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND composition_key LIKE ?",
                (f"%|{bt}",),
            ).fetchall()
        ]
        vtag = parse_version(title)[2]
        candidates = [
            c for c in pool
            if same_version(artist, title, c["artist"], c["title"])
            or (parse_version(c["title"])[2] == vtag and _same_untagged(artist, duration_ms, c))
        ]
    return _pick_best_candidate(candidates, duration_ms)
