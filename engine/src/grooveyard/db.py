"""SQLite store.

The track model mirrors the fields rekordbox and Serato share (title, artist, album, genre,
label, year, comment, rating, BPM, key, cues), so DJ-app sync maps onto it later.
A track with a file_path is owned; a track without one is known only from outside.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any

from . import config
from .music import composition_key, parse_version

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    artist TEXT NOT NULL DEFAULT '',
    album TEXT, genre TEXT, label TEXT, year INTEGER, comment TEXT, rating INTEGER,
    bpm REAL, key TEXT,                -- key is Camelot, e.g. '9A'
    duration_ms INTEGER, bitrate INTEGER,
    file_path TEXT UNIQUE,             -- set = owned (primary file copy)
    rekordbox_id TEXT UNIQUE,
    spotify_uri TEXT UNIQUE,
    youtube_id TEXT, cosine_id TEXT, deezer_id TEXT,
    preview_url TEXT, image_url TEXT,
    song_key TEXT NOT NULL DEFAULT '', -- version-agnostic identity (= composition_key), see music.identity
    composition_key TEXT NOT NULL DEFAULT '',
    version_key TEXT NOT NULL DEFAULT '',
    mix_kind TEXT NOT NULL DEFAULT 'original',
    added_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tracks_song_key ON tracks(song_key);

CREATE TABLE IF NOT EXISTS track_files (
    id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    file_path TEXT UNIQUE NOT NULL,
    bitrate INTEGER,
    rekordbox_id TEXT UNIQUE,
    quality_status TEXT NOT NULL DEFAULT 'unknown',
    is_primary INTEGER NOT NULL DEFAULT 1,
    added_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    tags_mtime REAL                    -- file time when the folder scan last read its tags
);
CREATE INDEX IF NOT EXISTS track_files_track ON track_files(track_id);

CREATE TABLE IF NOT EXISTS cues (
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                -- hot | memory | loop
    slot INTEGER, start_ms REAL NOT NULL, end_ms REAL, name TEXT, color TEXT, source TEXT
);
CREATE INDEX IF NOT EXISTS cues_track ON cues(track_id);

CREATE TABLE IF NOT EXISTS track_tags (
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    tag TEXT NOT NULL, source TEXT,
    PRIMARY KEY (track_id, tag)
);

CREATE TABLE IF NOT EXISTS analysis (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    embedding BLOB, emb_source TEXT,   -- file | preview
    bpm_est REAL, key_est TEXT, descriptors TEXT, error TEXT, analysed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS crates (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    spotify_uri TEXT,
    created_at REAL NOT NULL, synced_at REAL
);

CREATE TABLE IF NOT EXISTS crate_links (   -- playlists from other tools that feed a crate
    id INTEGER PRIMARY KEY,
    crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                -- spotify | rekordbox | serato
    ref TEXT NOT NULL,                 -- Spotify URI, rekordbox playlist id, Serato .crate path
    name TEXT NOT NULL,
    synced_at REAL, error TEXT,
    two_way INTEGER NOT NULL DEFAULT 0, -- 1 = sync also writes the crate's changes to the playlist
    read_only INTEGER NOT NULL DEFAULT 0, -- 1 = the owner chose to only read it; 0 with two_way=0 = not asked yet
    written TEXT,                      -- fingerprint of the Serato crate files as last written here
    UNIQUE (crate_id, kind, ref)
);

CREATE TABLE IF NOT EXISTS crate_link_tracks (
    link_id INTEGER NOT NULL REFERENCES crate_links(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    position INTEGER,
    PRIMARY KEY (link_id, track_id)
);

CREATE TABLE IF NOT EXISTS crate_tracks (
    crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    origin TEXT NOT NULL,              -- linked | kept | manual
    position INTEGER, added_at REAL NOT NULL,
    pushed INTEGER NOT NULL DEFAULT 1, -- 0 = kept but not yet on the linked Spotify playlist
    PRIMARY KEY (crate_id, track_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
    seed_id INTEGER NOT NULL DEFAULT 0, -- 0 = whole crate, else the explored track
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    scope TEXT NOT NULL,               -- outside | library
    score REAL NOT NULL, sound REAL, tempo REAL, key REAL, agreement REAL, crate_fit REAL,
    sources TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL,
    PRIMARY KEY (crate_id, seed_id, track_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    decision TEXT NOT NULL,            -- keep | reject
    decided_at REAL NOT NULL,
    PRIMARY KEY (crate_id, track_id)
);

CREATE TABLE IF NOT EXISTS crate_seeds (   -- crate tracks the sources were asked about, and when
    crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    used_at REAL NOT NULL,
    PRIMARY KEY (crate_id, track_id)
);

CREATE TABLE IF NOT EXISTS downloads (     -- how the last download of a track ended
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    status TEXT NOT NULL,              -- done | failed
    source TEXT, error TEXT, updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, fetched_at REAL NOT NULL
);
"""

TRACK_FIELDS = (
    "title", "artist", "album", "genre", "label", "year", "comment", "rating", "bpm", "key",
    "duration_ms", "bitrate", "file_path", "rekordbox_id", "spotify_uri", "youtube_id",
    "cosine_id", "deezer_id", "preview_url", "image_url",
)

# Raise when embeddings are computed differently, so stored ones are never compared with new ones.
# 1: the model input is a power mel spectrogram
EMBEDDING_VERSION = 1

_local = threading.local()
_init_lock = threading.Lock()
_initialized: set[str] = set()


LOSSLESS_EXT = {".flac", ".wav", ".aiff", ".aif", ".alac"}
_QUALITY_RANK = {"lossless": 4, "ok": 3, "unknown": 2, "low": 1}


def quality_status(file_path: str | None, bitrate: int | None) -> str:
    """Classify a file copy's audio quality: lossless | ok (>=320) | low (<320) | unknown."""
    if file_path and Path(file_path).suffix.lower() in LOSSLESS_EXT:
        return "lossless"
    if bitrate is not None and bitrate >= 320:
        return "ok"
    if bitrate is not None and bitrate > 0:
        return "low"
    return "unknown"


def _file_rank(row: sqlite3.Row | dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        _QUALITY_RANK.get(row["quality_status"], 0),
        int(row["bitrate"] or 0),
        1 if row["rekordbox_id"] else 0,
        -int(row["id"]),
    )


def _elect_primary_file(track_id: int, conn: sqlite3.Connection, *, clear_if_empty: bool = False) -> dict[str, Any] | None:
    files = conn.execute("SELECT * FROM track_files WHERE track_id=? ORDER BY id", (track_id,)).fetchall()
    if not files:
        if clear_if_empty:
            conn.execute(
                "UPDATE tracks SET file_path=NULL, bitrate=NULL, rekordbox_id=NULL, updated_at=? WHERE id=?",
                (time.time(), track_id),
            )
        return None
    best = max(files, key=_file_rank)
    now = time.time()
    conn.execute("UPDATE track_files SET is_primary=0 WHERE track_id=? AND id!=?", (track_id, best["id"]))
    conn.execute("UPDATE track_files SET is_primary=1 WHERE id=?", (best["id"],))
    conn.execute(
        "UPDATE tracks SET file_path=?, bitrate=?, rekordbox_id=?, updated_at=? WHERE id=?",
        (best["file_path"], best["bitrate"], best["rekordbox_id"], now, track_id),
    )
    return dict(best)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
    if "composition_key" not in cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN composition_key TEXT NOT NULL DEFAULT ''")
    if "version_key" not in cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN version_key TEXT NOT NULL DEFAULT ''")
    if "mix_kind" not in cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN mix_kind TEXT NOT NULL DEFAULT 'original'")
    analysis_cols = {r["name"] for r in conn.execute("PRAGMA table_info(analysis)").fetchall()}
    if "descriptors" not in analysis_cols:
        conn.execute("ALTER TABLE analysis ADD COLUMN descriptors TEXT")
    file_cols = {r["name"] for r in conn.execute("PRAGMA table_info(track_files)").fetchall()}
    if "tags_mtime" not in file_cols:
        conn.execute("ALTER TABLE track_files ADD COLUMN tags_mtime REAL")
    link_cols = {r["name"] for r in conn.execute("PRAGMA table_info(crate_links)").fetchall()}
    if "two_way" not in link_cols:
        conn.execute("ALTER TABLE crate_links ADD COLUMN two_way INTEGER NOT NULL DEFAULT 0")
    if "read_only" not in link_cols:
        conn.execute("ALTER TABLE crate_links ADD COLUMN read_only INTEGER NOT NULL DEFAULT 0")
    if "written" not in link_cols:
        conn.execute("ALTER TABLE crate_links ADD COLUMN written TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS tracks_composition_key ON tracks(composition_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS tracks_version_key ON tracks(version_key)")

    missing_v = conn.execute("SELECT id, artist, title FROM tracks WHERE version_key = ''").fetchall()
    for row in missing_v:
        ck = composition_key(row["artist"], row["title"])
        _, mk, vtag = parse_version(row["title"])
        vk = f"{ck}|{vtag}"
        conn.execute(
            "UPDATE tracks SET song_key=?, composition_key=?, version_key=?, mix_kind=? WHERE id=?",
            (ck, ck, vk, mk, row["id"]),
        )

    missing_f = conn.execute(
        "SELECT id, file_path, bitrate, rekordbox_id, added_at, updated_at FROM tracks"
        " WHERE file_path IS NOT NULL"
        " AND file_path NOT IN (SELECT file_path FROM track_files)"
    ).fetchall()
    for row in missing_f:
        has_any = conn.execute("SELECT 1 FROM track_files WHERE track_id=? LIMIT 1", (row["id"],)).fetchone()
        qs = quality_status(row["file_path"], row["bitrate"])
        conn.execute(
            "INSERT OR IGNORE INTO track_files"
            " (track_id, file_path, bitrate, rekordbox_id, quality_status, is_primary, added_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["id"],
                row["file_path"],
                row["bitrate"],
                row["rekordbox_id"],
                qs,
                0 if has_any else 1,
                row["added_at"],
                row["updated_at"],
            ),
        )
        if has_any:
            _elect_primary_file(row["id"], conn)


def _drop_outdated_embeddings(conn: sqlite3.Connection) -> None:
    """Forget embeddings made by an older version; the tracks count as not analysed. Tempo and key
    estimates don't depend on the embedding and stay."""
    if conn.execute("PRAGMA user_version").fetchone()[0] >= EMBEDDING_VERSION:
        return
    conn.execute("UPDATE analysis SET embedding=NULL, emb_source=NULL, descriptors=NULL WHERE embedding IS NOT NULL")
    conn.execute(f"PRAGMA user_version={EMBEDDING_VERSION}")


def _init_database(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    with tx(conn):
        _migrate_schema(conn)
        _drop_outdated_embeddings(conn)
        # crates.spotify_uri predates crate_links
        conn.execute(
            "INSERT OR IGNORE INTO crate_links (crate_id, kind, ref, name)"
            " SELECT id, 'spotify', spotify_uri, name FROM crates WHERE spotify_uri IS NOT NULL"
        )
        conn.execute("UPDATE crates SET spotify_uri=NULL WHERE spotify_uri IS NOT NULL")
        conn.execute("UPDATE crate_tracks SET origin='linked' WHERE origin='spotify'")
        _merge_serato_links(conn)


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or config.db_path()
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    key = str(path)
    conn = conns.get(key)
    if conn is None:
        norm_key = os.path.normcase(os.path.abspath(key))
        existed = Path(path).exists()
        conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        if not existed or norm_key not in _initialized:
            with _init_lock:
                has_tables = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='track_files'"
                ).fetchone()
                if norm_key not in _initialized or has_tables is None:
                    _init_database(conn)
                    _initialized.add(norm_key)
        conns[key] = conn
    return conn


def _merge_serato_links(conn: sqlite3.Connection) -> None:
    """Serato links used to point at one drive's .crate file; now they name the crate, which
    covers every drive. Same-named links in one crate collapse into one."""
    stale = conn.execute("SELECT id, crate_id, ref, name FROM crate_links WHERE kind='serato' AND ref LIKE '%.crate'").fetchall()
    for lid, cid, ref, name in stale:
        stem = PureWindowsPath(ref).stem
        if conn.execute("SELECT 1 FROM crate_links WHERE crate_id=? AND kind='serato' AND ref=?", (cid, stem)).fetchone():
            conn.execute("DELETE FROM crate_links WHERE id=?", (lid,))
        else:
            conn.execute("UPDATE crate_links SET ref=?, name=? WHERE id=?", (stem, re.sub(r" \([A-Z]:\)$", "", name or stem), lid))


@contextmanager
def tx(conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
    conn = conn or connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def rows(sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in connect().execute(sql, tuple(params)).fetchall()]


def one(sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
    r = connect().execute(sql, tuple(params)).fetchone()
    return dict(r) if r else None


def attach_file(
    track_id: int,
    file_path: str,
    bitrate: int | None = None,
    rekordbox_id: str | None = None,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Attach or update a file copy for a track, elect the best primary copy, and sync tracks."""
    conn = conn or connect()
    now = time.time()
    existing = conn.execute("SELECT * FROM track_files WHERE file_path=?", (file_path,)).fetchone()
    if existing:
        if int(existing["track_id"]) != int(track_id):
            raise ValueError(f"file_path already attached to track {existing['track_id']}")
        new_bitrate = bitrate if bitrate is not None else existing["bitrate"]
        new_rb = rekordbox_id if rekordbox_id is not None else existing["rekordbox_id"]
        if new_rb is not None:
            conn.execute(
                "UPDATE track_files SET rekordbox_id=NULL WHERE track_id=? AND rekordbox_id=? AND id!=?",
                (track_id, new_rb, existing["id"]),
            )
        qs = quality_status(file_path, new_bitrate)
        conn.execute(
            "UPDATE track_files SET bitrate=?, rekordbox_id=?, quality_status=?, updated_at=? WHERE id=?",
            (new_bitrate, new_rb, qs, now, existing["id"]),
        )
        file_id = int(existing["id"])
    else:
        if rekordbox_id is not None:
            conn.execute(
                "UPDATE track_files SET rekordbox_id=NULL WHERE track_id=? AND rekordbox_id=?",
                (track_id, rekordbox_id),
            )
        qs = quality_status(file_path, bitrate)
        cur = conn.execute(
            "INSERT INTO track_files"
            " (track_id, file_path, bitrate, rekordbox_id, quality_status, is_primary, added_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
            (track_id, file_path, bitrate, rekordbox_id, qs, now, now),
        )
        file_id = int(cur.lastrowid)
    _elect_primary_file(track_id, conn)
    return file_id


def replace_track_file(
    track_id: int,
    new_file_path: str,
    bitrate: int | None = None,
    rekordbox_id: str | None = None,
    old_file_path: str | None = None,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Replace/upgrade a lower-quality file copy in track_files while preserving track identity and history."""
    conn = conn or connect()
    files = conn.execute(
        "SELECT * FROM track_files WHERE track_id=? ORDER BY is_primary DESC, id ASC", (track_id,)
    ).fetchall()
    target = None
    if old_file_path is not None:
        target = next((f for f in files if f["file_path"] == old_file_path), None)
    elif files:
        new_rank = (_QUALITY_RANK.get(quality_status(new_file_path, bitrate), 0), int(bitrate or 0))
        primary = files[0]
        primary_rank = (_QUALITY_RANK.get(primary["quality_status"], 0), int(primary["bitrate"] or 0))
        if len(files) == 1 or new_rank >= primary_rank:
            target = primary
        else:
            target = min(files, key=_file_rank)

    if target is not None:
        if target["file_path"] == new_file_path:
            now = time.time()
            new_rb = rekordbox_id if rekordbox_id is not None else target["rekordbox_id"]
            if new_rb is not None:
                conn.execute(
                    "UPDATE track_files SET rekordbox_id=NULL WHERE track_id=? AND rekordbox_id=? AND id!=?",
                    (track_id, new_rb, target["id"]),
                )
            qs = quality_status(new_file_path, bitrate)
            conn.execute(
                "UPDATE track_files SET bitrate=?, rekordbox_id=?, quality_status=?, updated_at=? WHERE id=?",
                (bitrate, new_rb, qs, now, target["id"]),
            )
            _elect_primary_file(track_id, conn)
            return int(target["id"])
        conn.execute("DELETE FROM track_files WHERE id=?", (target["id"],))
        conn.execute(
            "UPDATE tracks SET file_path=NULL, bitrate=NULL, rekordbox_id=NULL WHERE id=? AND file_path=?",
            (track_id, target["file_path"]),
        )
    return attach_file(track_id, new_file_path, bitrate=bitrate, rekordbox_id=rekordbox_id, conn=conn)


def files_for_track(track_id: int, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    """Return all file copies attached to a track, primary copy first."""
    conn = conn or connect()
    return [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM track_files WHERE track_id=? ORDER BY is_primary DESC, id ASC", (track_id,)
        ).fetchall()
    ]


def _identity_fields(artist: str | None, title: str | None) -> dict[str, str]:
    ck = composition_key(artist, title)
    _, mk, vtag = parse_version(title)
    return {
        "song_key": ck,
        "composition_key": ck,
        "version_key": f"{ck}|{vtag}",
        "mix_kind": mk,
    }


def _find_existing_track(data: dict[str, Any], conn: sqlite3.Connection) -> int | None:
    if data.get("file_path"):
        row = conn.execute("SELECT id FROM tracks WHERE file_path=?", (data["file_path"],)).fetchone()
        if row:
            return int(row[0])
        row = conn.execute("SELECT track_id FROM track_files WHERE file_path=?", (data["file_path"],)).fetchone()
        if row:
            return int(row[0])
    if data.get("rekordbox_id"):
        row = conn.execute("SELECT id FROM tracks WHERE rekordbox_id=?", (data["rekordbox_id"],)).fetchone()
        if row:
            return int(row[0])
        row = conn.execute("SELECT track_id FROM track_files WHERE rekordbox_id=?", (data["rekordbox_id"],)).fetchone()
        if row:
            return int(row[0])
    if data.get("spotify_uri"):
        row = conn.execute("SELECT id FROM tracks WHERE spotify_uri=?", (data["spotify_uri"],)).fetchone()
        if row:
            return int(row[0])
    return None


def upsert_track(data: dict[str, Any], conn: sqlite3.Connection | None = None) -> int:
    """Insert or merge a track, matching on file_path, rekordbox_id or spotify_uri.

    Non-empty incoming values win; existing values are kept where the incoming one is empty.
    """
    conn = conn or connect()
    data = {k: v for k, v in data.items() if k in TRACK_FIELDS}
    existing_id = _find_existing_track(data, conn)
    now = time.time()
    if existing_id is not None:
        sets = {k: v for k, v in data.items() if v not in (None, "")}
        incoming_file = sets.pop("file_path", None)
        incoming_bitrate = sets.pop("bitrate", None) if incoming_file else None
        incoming_rb = sets.pop("rekordbox_id", None) if incoming_file else None
        if "title" in sets or "artist" in sets:
            cur = conn.execute("SELECT artist, title FROM tracks WHERE id=?", (existing_id,)).fetchone()
            sets.update(_identity_fields(sets.get("artist", cur[0]), sets.get("title", cur[1])))
        sets["updated_at"] = now
        conn.execute(
            f"UPDATE tracks SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
            (*sets.values(), existing_id),
        )
        if incoming_file:
            attach_file(existing_id, incoming_file, bitrate=incoming_bitrate, rekordbox_id=incoming_rb, conn=conn)
        return existing_id
    data = {"title": "", "artist": "", **data}
    data.update(_identity_fields(data["artist"], data["title"]))
    data["added_at"] = data["updated_at"] = now
    cur = conn.execute(
        f"INSERT INTO tracks ({', '.join(data)}) VALUES ({', '.join('?' * len(data))})",
        tuple(data.values()),
    )
    tid = int(cur.lastrowid)
    if data.get("file_path"):
        attach_file(tid, data["file_path"], bitrate=data.get("bitrate"), rekordbox_id=data.get("rekordbox_id"), conn=conn)
    return tid


def merge_tracks(keep_id: int, drop_id: int, conn: sqlite3.Connection | None = None) -> None:
    """Fold an outside or duplicate track into the kept track, preserving all file copies."""
    conn = conn or connect()
    drop = conn.execute("SELECT * FROM tracks WHERE id=?", (drop_id,)).fetchone()
    if drop is None or keep_id == drop_id:
        return
    sync_tables = [
        r[0] for r in conn.execute(  # made on first use by sync_state
            "SELECT name FROM sqlite_master WHERE type='table'"
            " AND name IN ('crate_link_baseline', 'crate_link_pushed', 'crate_removals')"
        ).fetchall()
    ]
    for table in ("crate_tracks", "crate_link_tracks", "decisions", *sync_tables):
        conn.execute(
            f"UPDATE OR IGNORE {table} SET track_id=? WHERE track_id=?", (keep_id, drop_id)
        )
        conn.execute(f"DELETE FROM {table} WHERE track_id=?", (drop_id,))
    conn.execute("DELETE FROM recommendations WHERE track_id=?", (drop_id,))
    conn.execute("UPDATE track_files SET track_id=?, is_primary=0 WHERE track_id=?", (keep_id, drop_id))
    carry = {k: drop[k] for k in ("spotify_uri", "youtube_id", "cosine_id", "deezer_id", "preview_url", "image_url") if drop[k]}
    conn.execute("DELETE FROM tracks WHERE id=?", (drop_id,))
    if carry:
        keep = conn.execute("SELECT * FROM tracks WHERE id=?", (keep_id,)).fetchone()
        sets = {k: v for k, v in carry.items() if not keep[k]}
        if sets:
            conn.execute(f"UPDATE tracks SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?", (*sets.values(), keep_id))
    if conn.execute("SELECT 1 FROM track_files WHERE track_id=? LIMIT 1", (keep_id,)).fetchone():
        _elect_primary_file(keep_id, conn)


# ---------- backup ----------
BACKUP_KEEP = 5
BACKUP_EVERY = 86400


def backup() -> Path | None:
    """Copy the database to data_dir/backups, at most once a day, keeping the newest BACKUP_KEEP.

    A database without crates is not copied, so an emptied one never pushes out good backups.
    """
    src_path = config.db_path()
    if not src_path.is_file():
        return None
    folder = config.data_dir() / "backups"
    folder.mkdir(exist_ok=True)
    pattern = f"{src_path.stem}-????????-??????.db"
    done = sorted(folder.glob(pattern))
    if done and 0 <= time.time() - done[-1].stat().st_mtime < BACKUP_EVERY:
        return None
    dest = folder / f"{src_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}.db"
    tmp = folder / f"{src_path.stem}.part"
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(src_path, timeout=30)) as src:
        if not src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='crates'").fetchone():
            return None
        if not src.execute("SELECT 1 FROM crates LIMIT 1").fetchone():
            return None
        with closing(sqlite3.connect(tmp)) as dst:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")  # one self-contained file
            check = dst.execute("PRAGMA quick_check").fetchone()[0]
    if check != "ok":
        tmp.unlink()
        raise RuntimeError(f"database backup is damaged: {check}")
    os.replace(tmp, dest)
    for old in sorted(folder.glob(pattern))[:-BACKUP_KEEP]:
        old.unlink(missing_ok=True)
    return dest


# ---------- cache ----------
def cache_get(key: str, max_age: float) -> Any | None:
    r = connect().execute("SELECT value, fetched_at FROM cache WHERE key=?", (key,)).fetchone()
    if r and time.time() - r[1] < max_age:
        return json.loads(r[0])
    return None


def cache_put(key: str, value: Any) -> None:
    connect().execute(
        "INSERT OR REPLACE INTO cache (key, value, fetched_at) VALUES (?, ?, ?)",
        (key, json.dumps(value, ensure_ascii=False), time.time()),
    )


def cache_drop(*keys: str) -> None:
    connect().executemany("DELETE FROM cache WHERE key=?", [(k,) for k in keys])
