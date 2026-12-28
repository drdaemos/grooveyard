"""Library: rekordbox collection (read-only) plus files found in the music folders."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

from . import config, db
from .music import to_camelot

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
            with db.tx(conn):
                tid = db.upsert_track(
                    {
                        "rekordbox_id": str(c.ID),
                        "file_path": norm_path(c.FolderPath),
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
                        "bitrate": c.BitRate or None,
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


def _tags(path: Path) -> dict:
    import mutagen

    try:
        f = mutagen.File(path, easy=True)
    except Exception:  # noqa: BLE001  unreadable tags
        f = None
    get = (lambda k: (f.get(k) or [None])[0]) if f is not None and f.tags is not None else (lambda k: None)
    info = getattr(f, "info", None)
    year = (get("date") or "")[:4]
    return {
        "title": get("title") or path.stem,
        "artist": get("artist") or "",
        "album": get("album"),
        "genre": get("genre"),
        "year": int(year) if year.isdigit() else None,
        "bpm": float(get("bpm")) if (get("bpm") or "").replace(".", "", 1).isdigit() else None,
        "key": to_camelot(get("initialkey") or ""),
        "duration_ms": int(info.length * 1000) if info and getattr(info, "length", None) else None,
        "bitrate": int(info.bitrate / 1000) if info and getattr(info, "bitrate", None) else None,
    }


def scan_folders(folders: list[str], progress: Progress = lambda f, m: None) -> dict:
    """Add audio files that the library does not know yet."""
    known = {
        os.path.normcase(r["file_path"])
        for r in db.rows(
            "SELECT file_path FROM tracks WHERE file_path IS NOT NULL"
            " UNION SELECT file_path FROM track_files"
        )
    }
    new = []
    for folder in folders:
        for root, _, files in os.walk(folder):
            for name in files:
                p = Path(root) / name
                if p.suffix.lower() in AUDIO_EXT and os.path.normcase(norm_path(str(p))) not in known:
                    new.append(p)
    conn = db.connect()
    for i, p in enumerate(new):
        with db.tx(conn):
            db.upsert_track({"file_path": norm_path(str(p)), **_tags(p)}, conn)
        if i % 50 == 0:
            progress(i / max(len(new), 1), f"folders: {i}/{len(new)} new files")
    return {"new_files": len(new)}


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
    result["pruned"] = prune_outside(settings.music_folders)
    result.update(scan_folders(settings.music_folders, lambda f, m: progress(0.7 + f * 0.3, m)))
    result["folders"] = settings.music_folders
    result["owned"] = db.one("SELECT COUNT(*) n FROM tracks WHERE file_path IS NOT NULL")["n"]
    return result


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
    if not candidates:
        pool = [
            dict(r) for r in conn.execute(
                "SELECT id, artist, title, duration_ms FROM tracks WHERE file_path IS NOT NULL AND composition_key LIKE ?",
                (f"%|{bt}",),
            ).fetchall()
        ]
        candidates = [c for c in pool if same_song(artist, title, c["artist"], c["title"])]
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
    from .music import base_title, composition_key, same_version, version_key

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
        candidates = [c for c in pool if same_version(artist, title, c["artist"], c["title"])]
    return _pick_best_candidate(candidates, duration_ms)
