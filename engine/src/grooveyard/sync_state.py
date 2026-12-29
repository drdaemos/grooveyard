"""Cue-less two-way sync state: 3-way diff, baselines, crate removals and conflict tracking.

Sync covers strictly playlist/crate membership and standard track metadata (SYNC_FIELDS).
Cue points are intentionally excluded from two-way sync.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from . import db
from .music import identity, to_camelot

SYNC_FIELDS: tuple[str, ...] = (
    "title",
    "artist",
    "album",
    "genre",
    "label",
    "year",
    "comment",
    "rating",
    "bpm",
    "key",
)

BPM_TOLERANCE = 0.05

_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS crate_link_baseline (
        link_id INTEGER NOT NULL REFERENCES crate_links(id) ON DELETE CASCADE,
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        PRIMARY KEY (link_id, track_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS crate_link_pushed (  -- tracks the app itself put in a linked playlist
        link_id INTEGER NOT NULL REFERENCES crate_links(id) ON DELETE CASCADE,
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        pushed_at REAL NOT NULL,
        confirmed INTEGER NOT NULL DEFAULT 0,       -- 1 = the other side is known to have taken it
        PRIMARY KEY (link_id, track_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS crate_removals (
        crate_id INTEGER NOT NULL REFERENCES crates(id) ON DELETE CASCADE,
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        removed_at REAL NOT NULL,
        PRIMARY KEY (crate_id, track_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS track_sync_baseline (
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        app TEXT NOT NULL,
        field TEXT NOT NULL,
        value TEXT,
        synced_at REAL NOT NULL,
        PRIMARY KEY (track_id, app, field)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sync_conflicts (
        id INTEGER PRIMARY KEY,
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        app TEXT NOT NULL,
        field TEXT NOT NULL,
        base_value TEXT,
        local_value TEXT,
        external_value TEXT,
        detected_at REAL NOT NULL,
        resolved_at REAL,
        resolution TEXT,
        UNIQUE (track_id, app, field)
    )
    """,
)

_YEAR_PREFIX = re.compile(r"^(\d{4})(?:\D|$)")


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Lazily create sync state tables (idempotent and safe inside an open transaction)."""
    for stmt in _DDL:
        conn.execute(stmt)


@contextmanager
def _write_tx(conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
    c = conn or db.connect()
    ensure_schema(c)
    if c.in_transaction:
        yield c
    else:
        with db.tx(c):
            yield c


# ---------- value normalisation & comparison ----------
def normalize_value(field_name: str, value: Any) -> Any:
    """Normalize a track metadata field value for storage and comparison."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        value = s

    if field_name == "year":
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                return None
            y = int(value)
            return y if y > 0 else None
        s = str(value).strip()
        m = _YEAR_PREFIX.match(s)
        if m:
            y = int(m.group(1))
            return y if y > 0 else None
        try:
            y = int(float(s))
            return y if y > 0 else None
        except ValueError:
            return None

    if field_name == "rating":
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                return None
            return int(value)
        try:
            return int(float(str(value).strip()))
        except ValueError:
            return None

    if field_name == "bpm":
        if isinstance(value, bool):
            return None
        try:
            b = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(b) or b <= 0:
            return None
        return b

    if field_name == "key":
        s = str(value).strip()
        if not s:
            return None
        return to_camelot(s) or s

    s = str(value).strip()
    return s if s else None


def serialize_value(field_name: str, value: Any) -> str | None:
    """Serialize a normalized field value to TEXT (or None) for SQLite baseline/conflict storage."""
    norm = normalize_value(field_name, value)
    if norm is None:
        return None
    return str(norm)


def values_equal(field_name: str, a: Any, b: Any) -> bool:
    """Compare two values of `field_name` after normalization (with BPM tolerance)."""
    na = normalize_value(field_name, a)
    nb = normalize_value(field_name, b)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    if field_name == "bpm":
        return abs(float(na) - float(nb)) <= BPM_TOLERANCE
    return na == nb


# ---------- pure 3-way diff ----------
@dataclass
class FieldDiff:
    to_local: dict[str, Any] = field(default_factory=dict)
    to_external: dict[str, Any] = field(default_factory=dict)
    conflicts: list[dict[str, Any]] = field(default_factory=list)


def diff_track_fields(
    base: dict[str, Any],
    local: dict[str, Any],
    external: dict[str, Any],
    fields: Iterable[str] = SYNC_FIELDS,
) -> FieldDiff:
    """3-way metadata diff between last-synced baseline, local track, and external app track."""
    result = FieldDiff()
    for fname in fields:
        l_val = normalize_value(fname, local.get(fname))
        e_val = normalize_value(fname, external.get(fname))
        if values_equal(fname, l_val, e_val):
            continue

        if fname not in base:
            # First sync for this field: fill empty side, or flag conflict if both differ and non-empty
            if l_val is None and e_val is not None:
                result.to_local[fname] = e_val
            elif e_val is None and l_val is not None:
                result.to_external[fname] = l_val
            else:
                result.conflicts.append(
                    {
                        "field": fname,
                        "base_value": None,
                        "local_value": l_val,
                        "external_value": e_val,
                    }
                )
            continue

        b_val = normalize_value(fname, base[fname])
        local_changed = not values_equal(fname, l_val, b_val)
        external_changed = not values_equal(fname, e_val, b_val)

        if external_changed and not local_changed:
            result.to_local[fname] = e_val
        elif local_changed and not external_changed:
            result.to_external[fname] = l_val
        elif local_changed and external_changed:
            result.conflicts.append(
                {
                    "field": fname,
                    "base_value": b_val,
                    "local_value": l_val,
                    "external_value": e_val,
                }
            )
    return result


@dataclass
class MembershipDiff:
    add_to_local: set[int] = field(default_factory=set)
    remove_from_local: set[int] = field(default_factory=set)
    add_to_external: set[int] = field(default_factory=set)
    remove_from_external: set[int] = field(default_factory=set)


def diff_playlist_membership(
    base_ids: set[int],
    local_ids: set[int],
    external_ids: set[int],
) -> MembershipDiff:
    """Standard 3-way set diff for playlist/crate membership."""
    base = set(base_ids)
    local = set(local_ids)
    external = set(external_ids)
    return MembershipDiff(
        add_to_local=external - local - base,
        remove_from_local=(base & local) - external,
        add_to_external=local - external - base,
        remove_from_external=(base & external) - local,
    )


# ---------- persistence: crate removals (separate from taste decisions) ----------
def record_removal(crate_id: int, track_id: int, conn: sqlite3.Connection | None = None) -> None:
    """Record an explicit crate removal tombstone without touching taste `decisions`."""
    now = time.time()
    with _write_tx(conn) as c:
        c.execute(
            "INSERT INTO crate_removals (crate_id, track_id, removed_at) VALUES (?, ?, ?)"
            " ON CONFLICT (crate_id, track_id) DO UPDATE SET removed_at=excluded.removed_at",
            (crate_id, track_id, now),
        )


def clear_removal(crate_id: int, track_id: int, conn: sqlite3.Connection | None = None) -> None:
    """Clear a crate removal tombstone (e.g. when the track is re-added to the crate)."""
    with _write_tx(conn) as c:
        c.execute("DELETE FROM crate_removals WHERE crate_id=? AND track_id=?", (crate_id, track_id))


def removed_track_ids(crate_id: int, conn: sqlite3.Connection | None = None) -> set[int]:
    """Return all track IDs explicitly removed from `crate_id`."""
    c = conn or db.connect()
    ensure_schema(c)
    rows = c.execute("SELECT track_id FROM crate_removals WHERE crate_id=?", (crate_id,)).fetchall()
    return {int(r[0]) for r in rows}


# ---------- persistence: playlist link baseline ----------
def get_link_baseline(link_id: int, conn: sqlite3.Connection | None = None) -> set[int]:
    """Return the set of track IDs recorded at the last successful sync for `link_id`."""
    c = conn or db.connect()
    ensure_schema(c)
    rows = c.execute("SELECT track_id FROM crate_link_baseline WHERE link_id=?", (link_id,)).fetchall()
    return {int(r[0]) for r in rows}


def set_link_baseline(
    link_id: int,
    track_ids: Iterable[int],
    conn: sqlite3.Connection | None = None,
) -> None:
    """Replace the baseline track ID set for `link_id`."""
    ids = [(link_id, int(tid)) for tid in set(track_ids)]
    with _write_tx(conn) as c:
        c.execute("DELETE FROM crate_link_baseline WHERE link_id=?", (link_id,))
        if ids:
            c.executemany(
                "INSERT OR IGNORE INTO crate_link_baseline (link_id, track_id) VALUES (?, ?)",
                ids,
            )


# ---------- persistence: tracks the app put in a linked playlist ----------
def pushed_tracks(link_id: int, conn: sqlite3.Connection | None = None) -> dict[int, tuple[float, bool]]:
    """`{track_id: (pushed_at, confirmed)}` for the tracks the app wrote to `link_id`."""
    c = conn or db.connect()
    ensure_schema(c)
    rows = c.execute("SELECT track_id, pushed_at, confirmed FROM crate_link_pushed WHERE link_id=?", (link_id,)).fetchall()
    return {int(r[0]): (r[1], bool(r[2])) for r in rows}


def record_push(link_id: int, added: Iterable[int], removed: Iterable[int], conn: sqlite3.Connection | None = None) -> None:
    """Note what was just written to a linked playlist, so the next sync does not read it back as
    a change made on the other side."""
    now = time.time()
    with _write_tx(conn) as c:
        for tid in added:
            c.execute(
                "INSERT INTO crate_link_pushed (link_id, track_id, pushed_at) VALUES (?, ?, ?)"
                " ON CONFLICT (link_id, track_id) DO UPDATE SET pushed_at=excluded.pushed_at, confirmed=0",
                (link_id, tid, now),
            )
            c.execute("INSERT OR IGNORE INTO crate_link_baseline (link_id, track_id) VALUES (?, ?)", (link_id, tid))
            c.execute("INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id) VALUES (?, ?)", (link_id, tid))
        for tid in removed:
            for table in ("crate_link_pushed", "crate_link_baseline", "crate_link_tracks"):
                c.execute(f"DELETE FROM {table} WHERE link_id=? AND track_id=?", (link_id, tid))


def confirm_pushed(link_id: int, track_ids: Iterable[int], conn: sqlite3.Connection | None = None) -> None:
    with _write_tx(conn) as c:
        c.executemany(
            "UPDATE crate_link_pushed SET confirmed=1 WHERE link_id=? AND track_id=?", [(link_id, t) for t in track_ids]
        )


# ---------- persistence: per-track field baseline ----------
def get_track_baseline(
    track_id: int,
    app: str,
    conn: sqlite3.Connection | None = None,
) -> dict[str, str | None]:
    """Return `{field: serialized_value}` for fields previously synced with `app`."""
    c = conn or db.connect()
    ensure_schema(c)
    rows = c.execute(
        "SELECT field, value FROM track_sync_baseline WHERE track_id=? AND app=?",
        (track_id, app),
    ).fetchall()
    return {r["field"]: r["value"] for r in rows}


def set_track_baseline(
    track_id: int,
    app: str,
    values: dict[str, Any],
    conn: sqlite3.Connection | None = None,
) -> None:
    """Upsert synced field baselines for `(track_id, app)` restricted to `SYNC_FIELDS`."""
    now = time.time()
    entries = [
        (track_id, app, fname, serialize_value(fname, val), now)
        for fname, val in values.items()
        if fname in SYNC_FIELDS
    ]
    if not entries:
        return
    with _write_tx(conn) as c:
        c.executemany(
            "INSERT INTO track_sync_baseline (track_id, app, field, value, synced_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (track_id, app, field) DO UPDATE SET"
            " value=excluded.value, synced_at=excluded.synced_at",
            entries,
        )


# ---------- persistence: sync conflicts ----------
def record_conflicts(
    track_id: int,
    app: str,
    conflicts: Iterable[dict[str, Any]],
    conn: sqlite3.Connection | None = None,
) -> list[int]:
    """Record or re-open field sync conflicts for `(track_id, app)` and return their IDs."""
    now = time.time()
    ids: list[int] = []
    with _write_tx(conn) as c:
        for item in conflicts:
            fname = item["field"]
            if fname not in SYNC_FIELDS:
                raise ValueError(f"unsupported sync field {fname!r}")
            raw_base = item["base_value"] if "base_value" in item else item.get("base")
            raw_local = item["local_value"] if "local_value" in item else item.get("local")
            raw_ext = item["external_value"] if "external_value" in item else item.get("external")
            c.execute(
                "INSERT INTO sync_conflicts"
                " (track_id, app, field, base_value, local_value, external_value, detected_at, resolved_at, resolution)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)"
                " ON CONFLICT (track_id, app, field) DO UPDATE SET"
                " base_value=excluded.base_value,"
                " local_value=excluded.local_value,"
                " external_value=excluded.external_value,"
                " detected_at=excluded.detected_at,"
                " resolved_at=NULL,"
                " resolution=NULL",
                (
                    track_id,
                    app,
                    fname,
                    serialize_value(fname, raw_base),
                    serialize_value(fname, raw_local),
                    serialize_value(fname, raw_ext),
                    now,
                ),
            )
            row = c.execute(
                "SELECT id FROM sync_conflicts WHERE track_id=? AND app=? AND field=?",
                (track_id, app, fname),
            ).fetchone()
            ids.append(int(row[0]))
    return ids


def list_conflicts(
    unresolved_only: bool = True,
    conn: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    """List recorded sync conflicts (unresolved only by default)."""
    c = conn or db.connect()
    ensure_schema(c)
    where = "WHERE sc.resolved_at IS NULL " if unresolved_only else ""
    rows = c.execute(
        "SELECT sc.*, t.title AS track_title, t.artist AS track_artist"
        " FROM sync_conflicts sc"
        " LEFT JOIN tracks t ON t.id = sc.track_id "
        f"{where}"
        "ORDER BY sc.id ASC"
    ).fetchall()
    return [dict(r) for r in rows]


def resolve_conflict(
    conflict_id: int,
    resolution: str,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Resolve a conflict in favour of `'local'` or `'external'`.

    - `'external'`: writes `external_value` to `tracks` and sets `track_sync_baseline` to
      `external_value` (local and external now match).
    - `'local'`: keeps `tracks` as-is and sets `track_sync_baseline` to `external_value`,
      so the next 3-way diff sees local as the sole changed side and pushes local to external.
    """
    if resolution not in ("local", "external"):
        raise ValueError("resolution must be 'local' or 'external'")
    now = time.time()
    with _write_tx(conn) as c:
        row = c.execute("SELECT * FROM sync_conflicts WHERE id=?", (conflict_id,)).fetchone()
        if row is None:
            raise ValueError(f"conflict {conflict_id} not found")
        track_id = int(row["track_id"])
        app = row["app"]
        fname = row["field"]
        if fname not in SYNC_FIELDS:
            raise ValueError(f"unsupported sync field {fname!r}")

        ext_typed = normalize_value(fname, row["external_value"])
        if resolution == "external":
            db_val = ("" if ext_typed is None else ext_typed) if fname in ("title", "artist") else ext_typed
            sets: dict[str, Any] = {fname: db_val, "updated_at": now}
            if fname in ("title", "artist"):
                cur = c.execute("SELECT artist, title FROM tracks WHERE id=?", (track_id,)).fetchone()
                if cur is not None:
                    new_artist = sets.get("artist", cur["artist"])
                    new_title = sets.get("title", cur["title"])
                    if hasattr(db, "_identity_fields"):
                        sets.update(db._identity_fields(new_artist, new_title))
                    else:
                        sets["song_key"] = identity(new_artist, new_title)
            c.execute(
                f"UPDATE tracks SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
                (*sets.values(), track_id),
            )

        # Baseline becomes external_value in both cases:
        # - for 'external': local == external == baseline (no-op on next sync)
        # - for 'local': local != baseline == external (next sync pushes local -> external)
        c.execute(
            "INSERT INTO track_sync_baseline (track_id, app, field, value, synced_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (track_id, app, field) DO UPDATE SET"
            " value=excluded.value, synced_at=excluded.synced_at",
            (track_id, app, fname, serialize_value(fname, ext_typed), now),
        )
        c.execute(
            "UPDATE sync_conflicts SET resolved_at=?, resolution=? WHERE id=?",
            (now, resolution, conflict_id),
        )
        updated = c.execute("SELECT * FROM sync_conflicts WHERE id=?", (conflict_id,)).fetchone()
        return dict(updated)
