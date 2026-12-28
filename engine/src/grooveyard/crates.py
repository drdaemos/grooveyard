"""Crates: the place where playlists from Spotify, rekordbox and Serato come together.

A crate links any number of source playlists. Syncing pulls every linked playlist into the crate:
tracks that appear in a source join it, tracks that left every source leave it. Tracks kept from
recommendations or added by hand stay. Kept tracks go to the crate's first Spotify playlist.
Writing to rekordbox and Serato comes with DJ-app sync (MVP.md); those links are read-only now.
"""
from __future__ import annotations

import logging
import os
import re
import time

from pathlib import Path
from typing import Any

from . import db, discovery, djapps, spotify, sync_state
from .library import find_owned
from .music import parse_version, same_song, same_version, version_key

log = logging.getLogger(__name__)
KINDS = ("spotify", "rekordbox", "serato")


def create(name: str, links: list[dict] | None = None) -> int:
    links = links or []
    if not name and links:
        name = re.sub(r" \([A-Z]:\)$", "", links[0].get("name") or "")  # Serato crates carry their drive
    with db.tx() as conn:
        cur = conn.execute("INSERT INTO crates (name, created_at) VALUES (?, ?)", (name or "Untitled crate", time.time()))
    cid = int(cur.lastrowid)
    for link in links:
        add_link(cid, link["kind"], link["ref"], link.get("name"))
    return cid


def add_link(crate_id: int, kind: str, ref: str, name: str | None = None) -> int:
    if kind not in KINDS:
        raise ValueError(f"unknown source {kind}")
    if kind == "spotify":
        ref = spotify.parse(ref, "playlist")
        name = name or spotify.playlist_name(ref)
    with db.tx() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO crate_links (crate_id, kind, ref, name) VALUES (?, ?, ?, ?)",
            (crate_id, kind, ref, name or ref),
        )
        row = conn.execute("SELECT id FROM crate_links WHERE crate_id=? AND kind=? AND ref=?", (crate_id, kind, ref)).fetchone()
    return int(row[0])


def remove_link(crate_id: int, link_id: int) -> None:
    with db.tx() as conn:
        conn.execute("DELETE FROM crate_links WHERE id=? AND crate_id=?", (link_id, crate_id))
        _drop_orphans(conn, crate_id)


def links(crate_id: int) -> list[dict]:
    return db.rows(
        "SELECT l.*, (SELECT COUNT(*) FROM crate_link_tracks lt WHERE lt.link_id=l.id) AS tracks"
        " FROM crate_links l WHERE l.crate_id=? ORDER BY l.id",
        (crate_id,),
    )


def rename(crate_id: int, name: str) -> None:
    db.connect().execute("UPDATE crates SET name=? WHERE id=?", (name, crate_id))


def delete(crate_id: int) -> None:
    db.connect().execute("DELETE FROM crates WHERE id=?", (crate_id,))


def upsert_outside(d: dict, conn=None) -> int:
    """Store a track known from outside, folding it into the owned track if it is the same version."""
    conn = conn or db.connect()
    tid: int | None = None
    if not (d.get("file_path") or d.get("rekordbox_id") or d.get("spotify_uri")):
        row = None
        if d.get("cosine_id"):
            row = conn.execute(
                "SELECT * FROM tracks WHERE cosine_id=? AND file_path IS NULL LIMIT 1", (d["cosine_id"],)
            ).fetchone()
        if row is None and d.get("youtube_id"):
            row = conn.execute(
                "SELECT * FROM tracks WHERE youtube_id=? AND file_path IS NULL LIMIT 1", (d["youtube_id"],)
            ).fetchone()
        if row is None and d.get("title"):
            vk = version_key(d.get("artist") or "", d.get("title") or "")
            row = conn.execute(
                "SELECT * FROM tracks WHERE version_key=? AND file_path IS NULL LIMIT 1", (vk,)
            ).fetchone()
        if row is not None:
            tid = int(row["id"])
            sets: dict[str, Any] = {}
            for field_name in ("youtube_id", "cosine_id", "preview_url", "image_url", "album", "duration_ms", "bpm", "key"):
                if not row[field_name] and d.get(field_name):
                    sets[field_name] = d[field_name]
            if sets:
                sets["updated_at"] = time.time()
                conn.execute(
                    f"UPDATE tracks SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
                    (*sets.values(), tid),
                )
    if tid is None:
        tid = db.upsert_track(d, conn)
    owned = find_owned(
        d.get("artist") or "",
        d.get("title") or "",
        d.get("duration_ms"),
        exact_version=True,
        conn=conn,
    )
    if owned and owned != tid:
        row = conn.execute("SELECT file_path FROM tracks WHERE id=?", (tid,)).fetchone()
        if row and not row[0]:
            db.merge_tracks(owned, tid, conn)
            return owned
    return tid


# ---------- sync ----------
def _read_link(link: dict) -> list[int]:
    """Track ids currently in a linked playlist, in order. Sets link["note"] when the playlist
    could only be read in part."""
    if link["kind"] == "spotify":
        tracks = spotify.playlist_tracks(link["ref"])
        previews = spotify.playlist_previews(link["ref"]) if len(tracks) <= 100 else {}
        conn = db.connect()
        ids = []
        with db.tx(conn):
            for t in tracks:
                if previews.get(t["spotify_uri"]):
                    t["preview_url"] = previews[t["spotify_uri"]]
                ids.append(upsert_outside(t, conn))
        return ids
    if link["kind"] == "rekordbox":
        return djapps.rekordbox_tracks(link["ref"])
    ids, missing = djapps.serato_tracks(link["ref"])
    # Serato keeps a crate file per drive, so a disconnected drive looks like removed tracks.
    before = [r["track_id"] for r in db.rows("SELECT track_id FROM crate_link_tracks WHERE link_id=? ORDER BY position", (link["id"],))]
    away = djapps.serato_unreachable(link["ref"], [t for t in before if t not in set(ids)])
    notes = []
    if away:
        notes.append(f"{', '.join(sorted(set(away.values())))} not connected: tracks kept from the last sync: {len(away)}")
    if missing:
        notes.append(f"left out because the file is missing: {len(missing)}")
    link["note"] = "; ".join(notes) or None
    return ids + list(away)


def _drop_orphans(conn, crate_id: int) -> None:
    """Linked tracks that no linked playlist holds any more leave the crate."""
    conn.execute(
        "DELETE FROM crate_tracks WHERE crate_id=? AND origin='linked' AND track_id NOT IN"
        " (SELECT lt.track_id FROM crate_link_tracks lt JOIN crate_links l ON l.id=lt.link_id WHERE l.crate_id=?)",
        (crate_id, crate_id),
    )


def sync(crate_id: int, progress=lambda f, m: None, *, push_djapps: bool = False) -> dict:
    """Pull every linked playlist into the crate, record link baselines, and push kept tracks to Spotify.

    Linked rekordbox/Serato playlists stay read-only unless `push_djapps=True` (or `push_djapp_links`
    is called explicitly).
    """
    if not db.one("SELECT id FROM crates WHERE id=?", (crate_id,)):
        raise ValueError("no such crate")
    result: dict = {"links": {}}
    all_links = links(crate_id)
    now = time.time()
    conn = db.connect()
    removed = sync_state.removed_track_ids(crate_id, conn=conn)
    for i, link in enumerate(all_links):
        progress(0.05 + 0.8 * i / max(len(all_links), 1), f"reading {link['kind']}: {link['name']}")
        try:
            ids = _read_link(link)
        except Exception as e:  # noqa: BLE001  one source failing keeps the others syncing
            log.warning("sync of %s %s failed: %s", link["kind"], link["name"], e)
            conn.execute("UPDATE crate_links SET error=? WHERE id=?", (str(e)[:300], link["id"]))
            result["links"][link["name"]] = f"error: {e}"
            continue
        with db.tx(conn):
            conn.execute("DELETE FROM crate_link_tracks WHERE link_id=?", (link["id"],))
            conn.executemany(
                "INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id, position) VALUES (?, ?, ?)",
                [(link["id"], tid, pos) for pos, tid in enumerate(ids)],
            )
            for pos, tid in enumerate(ids):
                if tid in removed:
                    continue
                conn.execute(
                    "INSERT INTO crate_tracks (crate_id, track_id, origin, position, added_at) VALUES (?, ?, 'linked', ?, ?)"
                    " ON CONFLICT (crate_id, track_id) DO UPDATE SET origin='linked', pushed=1,"
                    " position=COALESCE(crate_tracks.position, excluded.position)",
                    (crate_id, tid, pos, now),
                )
            sync_state.set_link_baseline(link["id"], ids, conn=conn)
            conn.execute("UPDATE crate_links SET synced_at=?, error=? WHERE id=?", (now, link.get("note"), link["id"]))
        result["links"][link["name"]] = len(ids)
    with db.tx(conn):
        _drop_orphans(conn, crate_id)
        conn.execute("UPDATE crates SET synced_at=? WHERE id=?", (now, crate_id))
    progress(0.9, "adding kept tracks to Spotify")
    try:
        result["pushed"] = push_pending(crate_id)
    except Exception as e:  # noqa: BLE001  stays pending for the next sync
        result["push_error"] = str(e)
    if push_djapps:
        progress(0.95, "pushing crate to DJ apps")
        result["djapps"] = push_djapp_links(crate_id)
    return result


def push_djapp_links(
    crate_id: int,
    *,
    serato_roots: list[Path] | None = None,
    rb_db: Any = None,
    check_rekordbox_running: bool = True,
) -> dict[str, Any]:
    """Push owned crate tracks back to linked Serato crates and rekordbox playlists (cue-less)."""
    if not db.one("SELECT id FROM crates WHERE id=?", (crate_id,)):
        raise ValueError("no such crate")

    crate_rows = db.rows(
        "SELECT t.id, t.file_path, t.rekordbox_id"
        " FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id"
        " WHERE ct.crate_id=?"
        " ORDER BY COALESCE(ct.position, 2147483647), ct.added_at, ct.track_id",
        (crate_id,),
    )
    all_links = [l for l in links(crate_id) if l["kind"] in ("serato", "rekordbox")]
    result: dict[str, Any] = {"serato": {}, "rekordbox": {}, "errors": {}}
    conn = db.connect()
    now = time.time()

    for link in all_links:
        kind = link["kind"]
        name = link["name"]
        try:
            if kind == "serato":
                owned = [(int(r["id"]), r["file_path"]) for r in crate_rows if r["file_path"]]
                unowned_skipped = len(crate_rows) - len(owned)
                # entries the library never took in (their files are missing) stay in the crate
                known = djapps.library_files()
                foreign = [p for p in djapps.serato_paths(link["ref"], roots=serato_roots) if os.path.normcase(p) not in known]
                write_res = djapps.write_serato_crate(
                    link["ref"],
                    [p for _, p in owned] + foreign,
                    roots=serato_roots,
                )
                skipped_paths = {djapps.norm_path(s).lower() for s in (write_res.get("skipped") or [])}
                written_ids = [tid for tid, p in owned if djapps.norm_path(p).lower() not in skipped_paths]
                with db.tx(conn):
                    conn.execute("DELETE FROM crate_link_tracks WHERE link_id=?", (link["id"],))
                    conn.executemany(
                        "INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id, position) VALUES (?, ?, ?)",
                        [(link["id"], tid, pos) for pos, tid in enumerate(written_ids)],
                    )
                    sync_state.set_link_baseline(link["id"], written_ids, conn=conn)
                    conn.execute("UPDATE crate_links SET synced_at=?, error=NULL WHERE id=?", (now, link["id"]))
                result["serato"][name] = {
                    "ref": link["ref"],
                    "written_tracks": len(written_ids),
                    "unowned_skipped": unowned_skipped,
                    "kept_unknown": len(foreign),
                    "written_files": write_res["written"],
                    "cleared_files": write_res["cleared"],
                    "skipped_paths": write_res["skipped"],
                }
            else:
                mapped = [
                    (int(r["id"]), str(r["rekordbox_id"]))
                    for r in crate_rows
                    if r["file_path"] and r["rekordbox_id"]
                ]
                unowned_or_unmapped_skipped = len(crate_rows) - len(mapped)
                write_res = djapps.write_rekordbox_playlist(
                    link["ref"],
                    [rbid for _, rbid in mapped],
                    rb_db=rb_db,
                    check_running=check_rekordbox_running,
                )
                missing_rb = set(write_res.get("skipped") or [])
                written_ids = [tid for tid, rbid in mapped if rbid not in missing_rb]
                with db.tx(conn):
                    conn.execute("DELETE FROM crate_link_tracks WHERE link_id=?", (link["id"],))
                    conn.executemany(
                        "INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id, position) VALUES (?, ?, ?)",
                        [(link["id"], tid, pos) for pos, tid in enumerate(written_ids)],
                    )
                    sync_state.set_link_baseline(link["id"], written_ids, conn=conn)
                    conn.execute("UPDATE crate_links SET synced_at=?, error=NULL WHERE id=?", (now, link["id"]))
                result["rekordbox"][name] = {
                    "ref": link["ref"],
                    "written_tracks": len(written_ids),
                    "added": write_res["added"],
                    "removed": write_res["removed"],
                    "unowned_or_unmapped_skipped": unowned_or_unmapped_skipped,
                    "missing_in_rekordbox": write_res["skipped"],
                    "backup": write_res["backup"],
                }
        except Exception as e:  # noqa: BLE001  one DJ app failing does not block the other
            log.warning("push to %s %s failed: %s", kind, name, e)
            conn.execute("UPDATE crate_links SET error=? WHERE id=?", (str(e)[:300], link["id"]))
            result[kind][name] = {"ref": link["ref"], "error": str(e)}
            result["errors"][name] = str(e)

    return result


def spotify_target(crate_id: int) -> dict | None:
    return db.one("SELECT * FROM crate_links WHERE crate_id=? AND kind='spotify' ORDER BY id LIMIT 1", (crate_id,))


def _spotify_match_score(artist_a: str, title_a: str, artist_b: str, title_b: str) -> float:
    """Prefer exact version match; allow composition fallback only for original/radio/extended."""
    if same_version(artist_a, title_a, artist_b, title_b):
        return 2.0
    _, kind, _ = parse_version(title_a)
    if kind in ("original", "radio", "extended") and same_song(artist_a, title_a, artist_b, title_b):
        return 1.0
    return 0.0


def push_pending(crate_id: int) -> int | str:
    target = spotify_target(crate_id)
    pending = db.rows(
        "SELECT t.id, t.artist, t.title, t.spotify_uri, t.image_url, t.preview_url, t.album"
        " FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id"
        " WHERE ct.crate_id=? AND ct.pushed=0",
        (crate_id,),
    )
    if not pending or not target:
        return 0
    if not spotify.cookie():
        return "login needed"

    to_push: list[tuple[int, str]] = []
    conn = db.connect()
    for p in pending:
        uri = p["spotify_uri"]
        if not uri:
            hit = discovery.resolve_spotify_uri(p["artist"], p["title"], spotify.search, _spotify_match_score)
            if not hit or not hit.get("spotify_uri"):
                continue
            uri = hit["spotify_uri"]
            with db.tx(conn):
                owner = conn.execute("SELECT id FROM tracks WHERE spotify_uri=?", (uri,)).fetchone()
                if owner is None or int(owner[0]) == int(p["id"]):
                    sets: dict[str, Any] = {"spotify_uri": uri, "updated_at": time.time()}
                    for field_name in ("image_url", "preview_url", "album"):
                        if not p.get(field_name) and hit.get(field_name):
                            sets[field_name] = hit[field_name]
                    conn.execute(
                        f"UPDATE tracks SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
                        (*sets.values(), p["id"]),
                    )
        to_push.append((int(p["id"]), uri))

    if not to_push:
        return 0

    unique_uris = list(dict.fromkeys(uri for _, uri in to_push))
    spotify.add_to_playlist(target["ref"], unique_uris)
    with db.tx(conn):
        for tid, _uri in to_push:
            conn.execute(
                "UPDATE crate_tracks SET pushed=1, origin='linked' WHERE crate_id=? AND track_id=?", (crate_id, tid)
            )
            conn.execute("INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id) VALUES (?, ?)", (target["id"], tid))
    return len(to_push)


# ---------- decisions ----------
def decide(crate_id: int, track_id: int, decision: str) -> dict:
    """Keep adds the track to the crate (and to its Spotify playlist); reject hides it for good."""
    if decision not in ("keep", "reject", "undo"):
        raise ValueError("decision must be keep, reject or undo")
    now = time.time()
    with db.tx() as conn:
        if decision == "undo":
            conn.execute("DELETE FROM decisions WHERE crate_id=? AND track_id=?", (crate_id, track_id))
            conn.execute("DELETE FROM crate_tracks WHERE crate_id=? AND track_id=? AND origin='kept' AND pushed=0", (crate_id, track_id))
            return {"ok": True}
        conn.execute(
            "INSERT OR REPLACE INTO decisions (crate_id, track_id, decision, decided_at) VALUES (?, ?, ?, ?)",
            (crate_id, track_id, decision, now),
        )
        if decision == "keep":
            sync_state.clear_removal(crate_id, track_id, conn=conn)
            has_spotify = conn.execute("SELECT 1 FROM crate_links WHERE crate_id=? AND kind='spotify'", (crate_id,)).fetchone()
            conn.execute(
                "INSERT OR IGNORE INTO crate_tracks (crate_id, track_id, origin, added_at, pushed) VALUES (?, ?, 'kept', ?, ?)",
                (crate_id, track_id, now, 0 if has_spotify else 1),
            )
        else:
            conn.execute("DELETE FROM crate_tracks WHERE crate_id=? AND track_id=? AND origin='kept'", (crate_id, track_id))
    result: dict = {"ok": True}
    if decision == "keep":
        try:
            result["pushed"] = push_pending(crate_id)
        except Exception as e:  # noqa: BLE001  stays pending; retried on next sync
            log.warning("push failed: %s", e)
            result["push_error"] = str(e)
    return result


def add_track(crate_id: int, track_id: int) -> None:
    with db.tx() as conn:
        sync_state.clear_removal(crate_id, track_id, conn=conn)
        conn.execute("DELETE FROM decisions WHERE crate_id=? AND track_id=? AND decision='reject'", (crate_id, track_id))
        conn.execute(
            "INSERT OR IGNORE INTO crate_tracks (crate_id, track_id, origin, added_at) VALUES (?, ?, 'manual', ?)",
            (crate_id, track_id, time.time()),
        )


def remove_track(crate_id: int, track_id: int) -> dict:
    """Take a track out of the crate and keep it out on later syncs via a crate removal tombstone.

    Does NOT write a taste `'reject'` into `decisions`. Removed from linked Spotify playlists too
    when logged in; DJ-app playlists are updated when `push_djapp_links` is run.
    """
    on_spotify = db.rows(
        "SELECT l.ref FROM crate_link_tracks lt JOIN crate_links l ON l.id=lt.link_id"
        " WHERE l.crate_id=? AND l.kind='spotify' AND lt.track_id=?",
        (crate_id, track_id),
    )
    uri = (db.one("SELECT spotify_uri FROM tracks WHERE id=?", (track_id,)) or {}).get("spotify_uri")
    result: dict = {"ok": True, "removed_on_spotify": 0}
    if on_spotify and uri:
        if spotify.cookie():
            for link in on_spotify:
                spotify.remove_from_playlist(link["ref"], [uri])
                result["removed_on_spotify"] += 1
        else:
            result["note"] = "Still on the Spotify playlist: log in to remove it there too"
    with db.tx() as conn:
        conn.execute("DELETE FROM crate_tracks WHERE crate_id=? AND track_id=?", (crate_id, track_id))
        sync_state.record_removal(crate_id, track_id, conn=conn)
        if result["removed_on_spotify"]:
            conn.execute(
                "DELETE FROM crate_link_tracks WHERE track_id=? AND link_id IN (SELECT id FROM crate_links WHERE crate_id=? AND kind='spotify')",
                (track_id, crate_id),
            )
    return result
