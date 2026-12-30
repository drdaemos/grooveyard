"""Crates: the place where playlists from Spotify, rekordbox and Serato come together.

A crate links any number of source playlists. Syncing pulls every linked playlist into the crate:
tracks that appear in a source join it, tracks that left every source leave it. Tracks kept from
recommendations or added by hand stay. Kept tracks go to the crate's first Spotify playlist.
A Spotify or Serato link can also sync both ways: then a change on either side reaches the other,
compared with what both held after the last sync. rekordbox links are read-only.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time

from pathlib import Path
from typing import Any

from . import db, discovery, djapps, spotify, sync_state
from .library import find_owned
from .music import parse_version, same_song, same_version, version_key

log = logging.getLogger(__name__)
KINDS = ("spotify", "rekordbox", "serato")
TWO_WAY_KINDS = ("spotify", "serato")
SOURCE_NAMES = {"spotify": "Spotify", "rekordbox": "rekordbox", "serato": "Serato"}
SPOTIFY_LAG = 600  # seconds in which a playlist may still be served without tracks just added
_sync_locks: dict[int, threading.Lock] = {}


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


def create_playlist(crate_id: int, kind: str) -> int:
    """Make a playlist or crate named after the crate in the other tool, synced both ways. The next
    sync fills it."""
    crate = db.one("SELECT name FROM crates WHERE id=?", (crate_id,))
    if not crate:
        raise ValueError("no such crate")
    if kind not in TWO_WAY_KINDS:
        raise ValueError(f"cannot create a playlist in {kind}")
    if kind == "spotify":
        ref = spotify.create_playlist(crate["name"])
    else:
        ref = djapps.serato_stem(crate["name"])
        if any(c["ref"].lower() == ref.lower() for c in djapps.serato_crates()):
            raise ValueError(f"Serato already has a crate named “{crate['name']}”. Link it instead")
        if djapps.is_serato_running():
            raise ValueError("Serato is open. Close it and try again")
    link_id = add_link(crate_id, kind, ref, crate["name"])
    set_two_way(crate_id, link_id, True)
    return link_id


def set_two_way(crate_id: int, link_id: int, on: bool) -> None:
    link = db.one("SELECT kind FROM crate_links WHERE id=? AND crate_id=?", (link_id, crate_id))
    if not link:
        raise ValueError("no such link")
    if on and link["kind"] not in TWO_WAY_KINDS:
        raise ValueError(f"{link['kind']} links are read-only")
    conn = db.connect()
    sync_state.ensure_schema(conn)
    with db.tx(conn):
        conn.execute("UPDATE crate_links SET two_way=?, read_only=? WHERE id=?", (int(on), int(not on), link_id))
        if not on:  # a read-only playlist feeds the crate with all it holds
            conn.execute("DELETE FROM crate_link_pushed WHERE link_id=?", (link_id,))


def undecided_links(crate_id: int | None = None) -> list[dict]:
    """Links that could sync both ways and that the owner has not decided on, in one crate or all."""
    return db.rows(
        "SELECT l.id, l.crate_id, l.kind, l.name, c.name AS crate FROM crate_links l JOIN crates c ON c.id=l.crate_id"
        f" WHERE l.two_way=0 AND l.read_only=0 AND l.kind IN ({','.join('?' * len(TWO_WAY_KINDS))}) AND (? IS NULL OR c.id=?)"
        " ORDER BY c.name COLLATE NOCASE, l.id",
        (*TWO_WAY_KINDS, crate_id, crate_id),
    )


def decide_links(link_ids: list[int], on: bool) -> None:
    for lid in link_ids:
        row = db.one("SELECT crate_id FROM crate_links WHERE id=?", (lid,))
        if row:
            set_two_way(row["crate_id"], lid, on)


def remove_link(crate_id: int, link_id: int) -> None:
    sync_state.ensure_schema(db.connect())
    with db.tx() as conn:
        # Without this, tracks that came from a two-way playlist would leave the crate, and with it
        # the other playlists that sync both ways.
        conn.execute(
            "UPDATE crate_tracks SET origin='manual' WHERE crate_id=? AND origin='linked' AND track_id IN"
            " (SELECT lt.track_id FROM crate_link_tracks lt JOIN crate_links l ON l.id=lt.link_id WHERE l.id=? AND l.two_way=1)",
            (crate_id, link_id),
        )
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
        uris = link["uris"] = {}  # an owned track may stand for several Spotify releases
        with db.tx(conn):
            for t in tracks:
                if previews.get(t["spotify_uri"]):
                    t["preview_url"] = previews[t["spotify_uri"]]
                ids.append(upsert_outside(t, conn))
                uris.setdefault(ids[-1], []).append(t["spotify_uri"])
        return list(dict.fromkeys(ids))
    if link["kind"] == "rekordbox":
        return djapps.rekordbox_tracks(link["ref"])
    if link["two_way"] and not djapps.serato_paths(link["ref"]):
        base = sync_state.get_link_baseline(link["id"])
        if base <= sync_state.pushed_tracks(link["id"]).keys():
            return []  # made by the app, and not in Serato (yet); _pull_two_way sorts out which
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
        " (SELECT lt.track_id FROM crate_link_tracks lt JOIN crate_links l ON l.id=lt.link_id WHERE l.crate_id=?"
        "  AND NOT EXISTS (SELECT 1 FROM crate_link_pushed p WHERE p.link_id=lt.link_id AND p.track_id=lt.track_id))",
        (crate_id, crate_id),
    )


def _pull_two_way(conn, crate_id: int, link: dict, ids: list[int], now: float) -> list[int]:
    """Bring changes made in a two-way playlist into the crate: tracks removed there leave it, and
    tracks added there again after a removal may come back. Returns the tracks the playlist holds."""
    base = sync_state.get_link_baseline(link["id"], conn=conn)
    pushed = sync_state.pushed_tracks(link["id"], conn=conn)
    present = set(ids)
    waiting = {t for t, (_, confirmed) in pushed.items() if not confirmed}
    missing = waiting - present
    if link["kind"] == "spotify":
        late = {t for t in missing if now - pushed[t][0] < SPOTIFY_LAG}
        ids, present, missing = ids + sorted(late), present | late, missing - late
    if missing and not waiting & present:
        # None of what the app wrote arrived. That is a write that did not take, not a removal.
        base -= missing
        with db.tx(conn):
            sync_state.record_push(link["id"], [], missing, conn=conn)
        link["note"] = "; ".join(filter(None, [
            link.get("note"), f"{SOURCE_NAMES[link['kind']]} did not take the last {len(missing)} added tracks; adding them again"]))
    if base and not ids:
        raise RuntimeError("it came back empty, so nothing was changed. To empty the crate, remove its tracks here")
    if link["kind"] != "serato" or link.get("written") != djapps.serato_fingerprint(link["ref"]):
        sync_state.confirm_pushed(link["id"], waiting & present, conn=conn)
    with db.tx(conn):
        for tid in base - present:
            conn.execute("DELETE FROM crate_tracks WHERE crate_id=? AND track_id=?", (crate_id, tid))
            sync_state.record_removal(crate_id, tid, conn=conn)
            sync_state.record_push(link["id"], [], [tid], conn=conn)
        if link["synced_at"]:
            # Spotify may still list a track for a while after its removal
            settled = now - (SPOTIFY_LAG if link["kind"] == "spotify" else 0)
            conn.executemany(
                "DELETE FROM crate_removals WHERE crate_id=? AND track_id=? AND removed_at<?",
                [(crate_id, tid, settled) for tid in present - base],
            )
    return ids


def _push_two_way(crate_id: int, link: dict, ids: list[int], progress=lambda m: None) -> dict:
    """Write the crate's changes to a two-way playlist. `ids` is what the playlist holds now."""
    rows = db.rows(
        "SELECT t.id, t.artist, t.title, t.spotify_uri, t.image_url, t.preview_url, t.album, t.file_path"
        " FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id WHERE ct.crate_id=?"
        " ORDER BY COALESCE(ct.position, 2147483647), ct.added_at, ct.track_id",
        (crate_id,),
    )
    in_crate, there = {r["id"] for r in rows}, set(ids)
    add = [r for r in rows if r["id"] not in there]
    remove = [t for t in ids if t not in in_crate]
    if link["kind"] == "serato":
        return _push_serato(link, add, remove)
    return _push_spotify(crate_id, link, add, remove, progress)


def _push_serato(link: dict, add: list[dict], remove: list[int]) -> dict:
    files = {r["id"]: r["file_path"] for r in add if r["file_path"] and os.path.exists(r["file_path"])}
    out = {"added": 0, "removed": 0, "left_out": len(add) - len(files)}
    listed: dict[int, list[str]] = {}
    known = djapps.library_files() if remove else {}
    for p in djapps.serato_paths(link["ref"]) if remove else []:
        listed.setdefault(known.get(os.path.normcase(p), 0), []).append(p)
    gone = [t for t in remove if t in listed]  # the others are on a drive that is not connected
    if not files and not gone and djapps.serato_has(link["ref"]):
        return out
    res = djapps.edit_serato_crate(link["ref"], list(files.values()), [p for t in gone for p in listed[t]])
    skipped = set(res["skipped"])
    added = [t for t, p in files.items() if p not in skipped]
    conn = db.connect()
    sync_state.ensure_schema(conn)
    with db.tx(conn):
        sync_state.record_push(link["id"], added, gone, conn=conn)
        conn.execute("UPDATE crate_links SET written=? WHERE id=?", (djapps.serato_fingerprint(link["ref"]), link["id"]))
    return {"added": len(added), "removed": len(gone), "left_out": out["left_out"] + len(skipped)}


def _push_spotify(crate_id: int, link: dict, add: list[dict], remove: list[int], progress) -> dict:
    out = {"added": 0, "removed": 0, "left_out": 0}
    if not add and not remove:
        return out
    if not spotify.cookie():
        raise spotify.SpotifyError("Log in to Spotify to write to this playlist")
    conn = db.connect()
    uris = link.get("uris") or {}
    if remove:
        own = {r["id"]: r["spotify_uri"] for t in remove for r in db.rows("SELECT id, spotify_uri FROM tracks WHERE id=?", (t,))}
        spotify.remove_from_playlist(link["ref"], list({u for t in remove for u in [*uris.get(t, []), own.get(t)] if u}))
        sync_state.record_push(link["id"], [], remove, conn=conn)
        out["removed"] = len(remove)
    there = {u for t, us in uris.items() if t not in set(remove) for u in us}
    batch: list[tuple[int, str]] = []

    def flush() -> None:
        new = list(dict.fromkeys(u for _, u in batch if u not in there))
        if new:
            spotify.add_to_playlist(link["ref"], new)
            there.update(new)
        with db.tx(conn):
            sync_state.record_push(link["id"], [t for t, _ in batch], [], conn=conn)
            conn.executemany("UPDATE crate_tracks SET pushed=1 WHERE crate_id=? AND track_id=?", [(crate_id, t) for t, _ in batch])
        out["added"] += len(new)
        batch.clear()

    sync_state.ensure_schema(conn)
    for i, row in enumerate(add):
        progress(f"looking up tracks on Spotify: {i + 1} of {len(add)}")
        uri = _spotify_uri(row, conn)
        if uri:
            batch.append((row["id"], uri))
        else:
            out["left_out"] += 1
        if len(batch) == 50:
            flush()
    if batch:
        flush()
    return out


def sync(*args, **kwargs) -> dict:
    """Sync one crate; see `_sync`. Two syncs of the same crate run one after the other."""
    crate_id = args[0] if args else kwargs["crate_id"]
    with _sync_locks.setdefault(crate_id, threading.Lock()):
        return _sync(*args, **kwargs)


def sync_all(progress=lambda f, m: None) -> dict:
    """Sync every crate that has a linked playlist."""
    todo = db.rows("SELECT id, name FROM crates WHERE id IN (SELECT crate_id FROM crate_links) ORDER BY name COLLATE NOCASE")
    problems = []
    for i, c in enumerate(todo):
        sync(c["id"], lambda f, m: progress((i + f) / len(todo), f"{c['name']}: {m}"))
        problems += [f"{c['name']}, {l['name']}: {l['error']}" for l in links(c["id"]) if l["error"]]
    return {"crates": len(todo), "problems": problems}


def _sync(crate_id: int, progress=lambda f, m: None, *, push_djapps: bool = False) -> dict:
    """Pull every linked playlist into the crate, record link baselines, push kept tracks to Spotify,
    and write the crate's changes to the playlists that sync both ways.

    `push_djapps=True` overwrites every linked rekordbox and Serato playlist; the app does not use it.
    """
    if not db.one("SELECT id FROM crates WHERE id=?", (crate_id,)):
        raise ValueError("no such crate")
    result: dict = {"links": {}}
    all_links = links(crate_id)
    now = time.time()
    conn = db.connect()
    sync_state.ensure_schema(conn)
    held: dict[int, list[int]] = {}  # what each two-way playlist holds
    for i, link in enumerate(all_links):
        progress(0.05 + 0.5 * i / max(len(all_links), 1), f"reading {link['kind']}: {link['name']}")
        try:
            ids = _read_link(link)
            if link["two_way"]:
                ids = held[link["id"]] = _pull_two_way(conn, crate_id, link, ids, now)
        except Exception as e:  # noqa: BLE001  one source failing keeps the others syncing
            log.warning("sync of %s %s failed: %s", link["kind"], link["name"], e)
            conn.execute("UPDATE crate_links SET error=? WHERE id=?", (str(e)[:300], link["id"]))
            result["links"][link["name"]] = f"error: {e}"
            continue
        removed = sync_state.removed_track_ids(crate_id, conn=conn)
        pushed = sync_state.pushed_tracks(link["id"], conn=conn)
        with db.tx(conn):
            conn.execute("DELETE FROM crate_link_tracks WHERE link_id=?", (link["id"],))
            conn.executemany(
                "INSERT OR IGNORE INTO crate_link_tracks (link_id, track_id, position) VALUES (?, ?, ?)",
                [(link["id"], tid, pos) for pos, tid in enumerate(ids)],
            )
            for pos, tid in enumerate(ids):
                if tid in removed or tid in pushed:  # a pushed track came from the crate itself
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
    result["written"] = {}
    for i, link in enumerate(l for l in all_links if l["id"] in held):
        at = 0.55 + 0.35 * i / len(held)
        progress(at, f"writing {link['kind']}: {link['name']}")
        try:
            out = _push_two_way(crate_id, link, held[link["id"]], lambda m: progress(at, m))
            result["written"][f"{SOURCE_NAMES[link['kind']]} “{link['name']}”"] = out
        except Exception as e:  # noqa: BLE001  what was not written stays pending for the next sync
            log.warning("writing %s %s failed: %s", link["kind"], link["name"], e)
            conn.execute("UPDATE crate_links SET error=? WHERE id=?", (f"not updated: {e}"[:300], link["id"]))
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


def _spotify_uri(p: dict, conn) -> str | None:
    """The track's Spotify URI, searched for and stored when it is not known yet."""
    if p["spotify_uri"]:
        return p["spotify_uri"]
    hit = discovery.resolve_spotify_uri(p["artist"], p["title"], spotify.search, _spotify_match_score)
    if not hit or not hit.get("spotify_uri"):
        return None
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
    return uri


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
        uri = _spotify_uri(p, conn)
        if not uri:
            continue
        to_push.append((int(p["id"]), uri))

    if not to_push:
        return 0

    sync_state.ensure_schema(conn)
    unique_uris = list(dict.fromkeys(uri for _, uri in to_push))
    spotify.add_to_playlist(target["ref"], unique_uris)
    with db.tx(conn):
        if target["two_way"]:
            sync_state.record_push(target["id"], [tid for tid, _ in to_push], [], conn=conn)
            conn.executemany("UPDATE crate_tracks SET pushed=1 WHERE crate_id=? AND track_id=?", [(crate_id, tid) for tid, _ in to_push])
            return len(to_push)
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
    when logged in; Serato crates that sync both ways follow on the next sync.
    """
    on_spotify = db.rows(
        "SELECT l.id, l.ref FROM crate_link_tracks lt JOIN crate_links l ON l.id=lt.link_id"
        " WHERE l.crate_id=? AND l.kind='spotify' AND lt.track_id=?",
        (crate_id, track_id),
    )
    uri = (db.one("SELECT spotify_uri FROM tracks WHERE id=?", (track_id,)) or {}).get("spotify_uri")
    result: dict = {"ok": True, "removed_on_spotify": 0}
    if on_spotify and uri:
        if spotify.cookie():
            for link in on_spotify:
                spotify.remove_from_playlist(link["ref"], [uri])
                sync_state.record_push(link["id"], [], [track_id])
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
