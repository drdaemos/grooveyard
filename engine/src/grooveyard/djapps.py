"""Read and safely write playlists/crates and standard tags for DJ apps (rekordbox, Serato).

Two-way sync intentionally excludes cue points: Serato `.crate` files and `mutagen(..., easy=True)`
standard tag updates never touch Serato GEOB cue frames, and rekordbox writes cover regular
playlists with process-running and automatic DB backup guards.
"""
from __future__ import annotations

import hashlib
import ntpath
import os
import re
import shutil
import string
import struct
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config, db
from .library import _tags, norm_path

# ---------- rekordbox ----------
_RB_FOLDER = 1


def rekordbox_playlists() -> list[dict]:
    from pyrekordbox import MasterDatabase

    rb = MasterDatabase()
    try:
        pls = list(rb.get_playlist())
        by_id = {str(p.ID): p for p in pls}

        def path(p) -> str:
            names = [p.Name]
            parent = by_id.get(str(p.ParentID))
            while parent is not None:
                names.append(parent.Name)
                parent = by_id.get(str(parent.ParentID))
            return " › ".join(reversed(names))

        return [
            {"ref": str(p.ID), "name": path(p), "smart": p.Attribute == 4}
            for p in pls
            if p.Attribute != _RB_FOLDER
        ]
    finally:
        rb.close()


def rekordbox_tracks(ref: str) -> list[int]:
    """Track ids (in the app's store) of a rekordbox playlist, in playlist order."""
    from pyrekordbox import MasterDatabase

    from .library import import_rekordbox

    rb = MasterDatabase()
    try:
        contents = list(rb.get_playlist_contents(ref))
    finally:
        rb.close()
    ids = [str(c.ID) for c in contents]
    known = {r["rekordbox_id"]: r["id"] for r in db.rows("SELECT id, rekordbox_id FROM tracks WHERE rekordbox_id IS NOT NULL")}
    if any(i not in known for i in ids):
        import_rekordbox()  # the collection grew since the last import
        known = {r["rekordbox_id"]: r["id"] for r in db.rows("SELECT id, rekordbox_id FROM tracks WHERE rekordbox_id IS NOT NULL")}
    return [known[i] for i in ids if i in known]


# ---------- Serato ----------
def serato_roots() -> list[Path]:
    """Serato keeps one _Serato_ folder in Music on the system drive and one at the root of each
    other drive it uses. Crate paths are relative to that drive's root."""
    roots = [Path.home() / "Music" / "_Serato_"]
    roots += [Path(f"{d}:\\_Serato_") for d in string.ascii_uppercase if d not in "AB"]
    return [r for r in roots if (r / "Subcrates").is_dir()]


def _tlv(b: bytes) -> Iterator[tuple[str, bytes]]:
    i = 0
    while i + 8 <= len(b):
        tag = b[i : i + 4].decode("latin-1")
        n = struct.unpack(">I", b[i + 4 : i + 8])[0]
        yield tag, b[i + 8 : i + 8 + n]
        i += 8 + n


def _crate_name(stem: str) -> str:
    return re.sub("␛␛([0-9a-f]{2})", lambda m: chr(int(m[1], 16)), stem.replace("%%", " › "))


def serato_stem(name: str) -> str:
    """File stem for a new top-level crate. Serato writes a character that file names can't hold
    as two escape signs and its hex code, and reads %% as a subcrate separator."""
    name = re.sub("%{2,}", "%", " ".join(name.split())).rstrip(". ")
    if not name:
        raise ValueError("The crate needs a name first")
    return re.sub(r'[\\/:*?"<>|]', lambda m: f"␛␛{ord(m[0]):02x}", name)


def _root_drive(root: Path) -> str:
    """The drive a _Serato_ folder's crate paths are relative to."""
    if root.parent.name.lower() == "music":  # ~/Music/_Serato_: the system drive
        return os.path.splitdrive(str(Path.home()))[0]
    return os.path.splitdrive(str(root))[0]


def serato_crates() -> list[dict]:
    """One entry per crate name. Serato splits a crate across drives, one file per drive; the
    app treats them as one crate, referenced by its file stem."""
    drives: dict[str, list[str]] = {}
    for root in serato_roots():
        for f in sorted((root / "Subcrates").glob("*.crate")):
            drives.setdefault(f.stem, []).append(_root_drive(root))
    return [{"ref": stem, "name": _crate_name(stem), "drives": d} for stem, d in sorted(drives.items())]


def _crate_files(ref: str, roots: list[Path] | None = None) -> list[tuple[Path, Path]]:
    """(_Serato_ folder, .crate file) for each drive that holds the crate."""
    roots = list(roots if roots is not None else serato_roots())
    if ref.lower().endswith(".crate"):
        own = Path(ref).parent.parent
        if own not in roots:
            roots.append(own)
        ref = Path(ref).stem
    files = [(root, root / "Subcrates" / f"{ref}.crate") for root in roots]
    return [(root, f) for root, f in files if f.is_file()]


def serato_paths(ref: str, roots: list[Path] | None = None) -> list[str]:
    """Track paths of a crate across every drive. `ref` is a crate stem, or (older links) a
    .crate file path, which is read along with the same crate on the other drives."""
    paths: list[str] = []
    for root, crate in _crate_files(ref, roots):
        drive = _root_drive(root)
        records = list(_tlv(crate.read_bytes()))
        if not any(tag == "vrsn" for tag, _ in records):  # an empty crate still has its header
            raise ValueError(f"unreadable Serato crate file: {crate}")
        for tag, value in records:
            if tag != "otrk":
                continue
            for sub, v in _tlv(value):
                if sub == "ptrk":
                    rel = v.decode("utf-16-be")
                    paths.append(norm_path(rel if os.path.splitdrive(rel)[0] else f"{drive}\\{rel}"))
    return list(dict.fromkeys(paths))


def library_files() -> dict[str, int]:
    """Track id by normalised path, for every file copy the library knows."""
    return {
        os.path.normcase(r["file_path"]): r["id"]
        for r in db.rows(
            "SELECT track_id AS id, file_path FROM track_files"
            " UNION ALL SELECT id, file_path FROM tracks WHERE file_path IS NOT NULL"
        )
    }


def serato_tracks(ref: str) -> tuple[list[int], list[str]]:
    """Track ids of a Serato crate's files, adding files the library does not know yet, and the
    paths that could not be added because the file is missing."""
    if not _crate_files(ref):
        raise FileNotFoundError("Serato crate not found; is its drive connected?")
    ids, missing = [], []
    conn = db.connect()
    known = library_files()
    for p in serato_paths(ref):
        tid = known.get(os.path.normcase(p))
        if tid is None and os.path.exists(p):
            with db.tx(conn):
                tid = db.upsert_track({"file_path": p, **_tags(Path(p))}, conn)
        if tid is not None:
            ids.append(tid)
        else:
            missing.append(p)
    return list(dict.fromkeys(ids)), missing


def serato_unreachable(ref: str, track_ids: list[int]) -> dict[int, str]:
    """Which of these tracks may still be in the crate on a drive that is not connected, and the
    drive. A file that the crate now lists under another drive letter does not count."""
    connected = {_root_drive(r).upper() for r in serato_roots()}
    listed = {ntpath.splitdrive(p)[1].lower() for p in serato_paths(ref)}
    out: dict[int, str] = {}
    for tid in track_ids:
        for f in db.files_for_track(tid):
            drive, tail = ntpath.splitdrive(f["file_path"])
            if drive.upper() not in connected and tail.lower() not in listed and not os.path.exists(f["file_path"]):
                out[tid] = drive.upper()
                break
    return out


# ---------- Serato writers ----------
_SERATO_CRATE_VERSION = "1.0/Serato ScratchLive Crate"
_NON_LOCAL_PREFIXES = ("http://", "https://", "spotify:", "soundcloud:", "tidal:", "beatport:")


def _encode_tlv(tag: str, payload: bytes) -> bytes:
    raw_tag = tag.encode("latin-1")
    if len(raw_tag) != 4:
        raise ValueError(f"Serato TLV tag must be 4 bytes, got {tag!r}")
    return raw_tag + struct.pack(">I", len(payload)) + payload


def encode_serato_crate(rel_paths: list[str]) -> bytes:
    """Encode drive-relative track paths into Serato's binary `.crate` TLV format."""
    parts = [_encode_tlv("vrsn", _SERATO_CRATE_VERSION.encode("utf-16-be"))]
    for p in rel_paths:
        if not p:
            continue
        _, tail = os.path.splitdrive(p)
        rel = tail.replace("\\", "/").lstrip("/")
        if not rel:
            continue
        parts.append(_encode_tlv("otrk", _encode_tlv("ptrk", rel.encode("utf-16-be"))))
    return b"".join(parts)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _is_drive_letter(drive: str) -> bool:
    return len(drive) == 2 and drive[1] == ":" and drive[0].isalpha()


def write_serato_crate(
    ref: str,
    file_paths: list[str],
    roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Write a Serato crate across drives atomically, matching `serato_paths(ref, roots=roots)`."""
    own_root: Path | None = None
    if ref.lower().endswith(".crate"):
        own_root = Path(ref).parent.parent
        stem = Path(ref).stem
    else:
        stem = ref

    # Group unique local file paths by uppercase drive letter, preserving order.
    by_drive: dict[str, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    skipped: list[str] = []
    for raw in file_paths:
        if not raw or not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned.lower().startswith(_NON_LOCAL_PREFIXES):
            skipped.append(raw)
            continue
        normed = norm_path(cleaned)
        drive, tail = os.path.splitdrive(normed)
        if not _is_drive_letter(drive):
            skipped.append(raw)
            continue
        rel = tail.lstrip("\\/").replace("\\", "/")
        if not rel:
            skipped.append(raw)
            continue
        key = os.path.normcase(normed)
        if key in seen:
            continue
        seen.add(key)
        by_drive.setdefault(drive.upper(), []).append((normed, rel))

    root_by_drive: dict[str, Path] = {}
    if roots is not None:
        candidate_roots = list(roots)
        for root in candidate_roots:
            root_by_drive.setdefault(_root_drive(root).upper(), root)
    else:
        candidate_roots = list(serato_roots())
        if own_root is not None and own_root not in candidate_roots:
            candidate_roots.append(own_root)
        for root in candidate_roots:
            root_by_drive.setdefault(_root_drive(root).upper(), root)
        sys_drive = os.path.splitdrive(str(Path.home()))[0].upper()
        for drv in by_drive:
            if drv not in root_by_drive:
                root_by_drive[drv] = (
                    Path.home() / "Music" / "_Serato_" if drv == sys_drive else Path(f"{drv}\\_Serato_")
                )

    written_roots: set[Path] = set()
    written_files: list[str] = []
    cleared_files: list[str] = []
    total_tracks = 0

    for drv, entries in by_drive.items():
        root = root_by_drive.get(drv)
        if root is None:
            skipped.extend(orig for orig, _ in entries)
            continue
        crate_path = root / "Subcrates" / f"{stem}.crate"
        _write_bytes_atomic(crate_path, encode_serato_crate([rel for _, rel in entries]))
        written_roots.add(root)
        written_files.append(str(crate_path))
        total_tracks += len(entries)

    # Clear stale `.crate` files on roots that no longer hold any tracks in this crate.
    empty_payload = encode_serato_crate([])
    for root in candidate_roots:
        if root in written_roots:
            continue
        crate_path = root / "Subcrates" / f"{stem}.crate"
        if crate_path.is_file():
            _write_bytes_atomic(crate_path, empty_payload)
            cleared_files.append(str(crate_path))

    return {
        "ref": stem,
        "written": written_files,
        "cleared": cleared_files,
        "tracks": total_tracks,
        "skipped": skipped,
    }


def is_serato_running() -> bool:
    import psutil

    for proc in psutil.process_iter(["name"]):
        try:
            if (proc.info.get("name") or "").lower().startswith("serato dj"):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return False


def serato_has(ref: str) -> bool:
    return bool(_crate_files(ref))


def serato_fingerprint(ref: str) -> str:
    """Changes when any of the crate's files changes."""
    h = hashlib.sha256()
    for _, f in _crate_files(ref):
        h.update(str(f).encode("utf-8") + b"\0" + f.read_bytes())
    return h.hexdigest()


SERATO_BACKUP_KEEP = 200  # one folder per crate write; crate files are small


def _backup_serato(files: list[tuple[str, Path]]) -> Path | None:
    files = [(drive, f) for drive, f in files if f.is_file()]
    if not files:
        return None
    base = config.data_dir() / "backups" / "serato"
    dest = base / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    for drive, f in files:
        folder = dest / (drive.rstrip(":") or "root")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, folder / f.name)
    for old in sorted(base.iterdir())[:-SERATO_BACKUP_KEEP]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def edit_serato_crate(ref: str, add: list[str], remove: list[str]) -> dict[str, Any]:
    """Add and remove track paths in a Serato crate, creating it if needed. Everything else in its
    files stays: column layout, order, and entries the app does not know.

    Serato 4 and 5 keep crates in a database and use these files for exchange: on start it reads
    the ones that changed since it last wrote them, and on exit it writes them all again. So it
    has to be closed, or its exit would undo the edit. Returns the paths it could not add, because
    Serato has no folder on their drive.
    """
    if is_serato_running():
        raise RuntimeError("Serato is open. Close it and sync again")
    roots: dict[str, Path] = {}
    for root, _ in _crate_files(ref):  # a drive's folder that already holds the crate goes first
        roots.setdefault(_root_drive(root).upper(), root)
    for root in serato_roots():
        roots.setdefault(_root_drive(root).upper(), root)
    if not roots:
        raise FileNotFoundError("No Serato folder found on this computer")

    additions: dict[str, list[str]] = {}
    skipped: list[str] = []
    for p in dict.fromkeys(add):
        drive, tail = os.path.splitdrive(norm_path(p))
        if drive.upper() in roots:
            additions.setdefault(drive.upper(), []).append(tail.replace("\\", "/").lstrip("/"))
        else:
            skipped.append(p)
    gone = {os.path.normcase(norm_path(p)) for p in remove}

    stem = Path(ref).stem if ref.lower().endswith(".crate") else ref
    existing = {f for _, f in _crate_files(ref)}
    targets = [(root, f) for root, f in _crate_files(ref)]
    targets += [
        (root, f) for drive, root in roots.items()
        if drive in additions and (f := root / "Subcrates" / f"{stem}.crate") not in existing
    ]
    if not targets:  # nothing to put in a new crate yet; Serato still gets to know it
        root = next(iter(roots.values()))
        targets = [(root, root / "Subcrates" / f"{stem}.crate")]

    writes: list[tuple[str, Path, bytes]] = []
    for root, f in targets:
        drive = _root_drive(root).upper()
        old = f.read_bytes() if f in existing else b""
        records = list(_tlv(old)) if old else [("vrsn", _SERATO_CRATE_VERSION.encode("utf-16-be"))]
        if old and b"".join(_encode_tlv(t, v) for t, v in records) != old:
            raise ValueError(f"unreadable Serato crate file: {f}")
        kept, have = [], set()
        for tag, value in records:
            if tag == "otrk":
                rel = next((v.decode("utf-16-be") for t, v in _tlv(value) if t == "ptrk"), "")
                key = os.path.normcase(norm_path(rel if os.path.splitdrive(rel)[0] else f"{drive}\\{rel}"))
                if key in gone:
                    continue
                have.add(key)
            kept.append(_encode_tlv(tag, value))
        if roots.get(drive) == root:
            for rel in additions.get(drive, []):
                if os.path.normcase(norm_path(f"{drive}\\{rel}")) not in have:
                    kept.append(_encode_tlv("otrk", _encode_tlv("ptrk", rel.encode("utf-16-be"))))
        new = b"".join(kept)
        if new != old:
            writes.append((drive, f, new))

    backup = _backup_serato([(drive, f) for drive, f, _ in writes])
    for _, f, data in writes:
        _write_bytes_atomic(f, data)
    return {"written": [str(f) for _, f, _ in writes], "skipped": skipped, "backup": str(backup) if backup else None}


# ---------- Safe rekordbox writers ----------
def is_rekordbox_running() -> bool:
    """Return True if rekordbox is currently running."""
    import psutil

    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        if name in ("rekordbox.exe", "rekordbox"):
            return True
    return False


def _rekordbox_db_path() -> Path | None:
    from pyrekordbox.config import get_config

    for ver in ("rekordbox7", "rekordbox6"):
        cfg = get_config(ver)
        if cfg and cfg.get("db_path"):
            p = Path(cfg["db_path"])
            if p.is_file():
                return p
    return None


def backup_rekordbox_db(db_path: Path, backup_dir: Path, keep: int = 5) -> Path:
    """Create a timestamped copy of `db_path` in `backup_dir` and rotate older backups beyond `keep`."""
    src = Path(db_path)
    if not src.is_file():
        raise FileNotFoundError(f"rekordbox database not found: {src}")
    dst_dir = Path(backup_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    dest = dst_dir / f"{src.stem}-{stamp}{src.suffix}"
    seq = 1
    while dest.exists():
        dest = dst_dir / f"{src.stem}-{stamp}-{seq:02d}{src.suffix}"
        seq += 1
    shutil.copyfile(src, dest)

    if keep >= 0:
        backups = sorted(
            (p for p in dst_dir.glob(f"{src.stem}-*{src.suffix}") if p.is_file()),
            key=lambda p: p.name,
        )
        excess = len(backups) - keep
        if excess > 0:
            for old in backups[:excess]:
                old.unlink(missing_ok=True)
    return dest


def write_rekordbox_playlist(
    playlist_ref: str,
    rekordbox_track_ids: list[str],
    *,
    rb_db: Any = None,
    check_running: bool = True,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Synchronize a regular rekordbox playlist's tracks safely.

    Uses pyrekordbox 0.5.0's `get_playlist(ID=...)`, `get_playlist_songs(PlaylistID=...)`,
    `remove_from_playlist(playlist, song)`, `add_to_playlist(playlist, content_id)`, and `commit()`.
    """
    if check_running and is_rekordbox_running():
        raise RuntimeError("rekordbox is running; close it before syncing")

    owns_db = rb_db is None
    backup_path: Path | None = None
    if owns_db:
        db_file = _rekordbox_db_path()
        if db_file is not None:
            target_dir = Path(backup_dir) if backup_dir is not None else config.data_dir() / "backups"
            backup_path = backup_rekordbox_db(db_file, target_dir)
        from pyrekordbox import MasterDatabase

        rb_db = MasterDatabase()

    try:
        desired_ids = list(dict.fromkeys(str(i) for i in rekordbox_track_ids if i is not None and str(i)))
        desired_set = set(desired_ids)

        plist = rb_db.get_playlist(ID=str(playlist_ref))
        if plist is None:
            raise ValueError(f"rekordbox playlist {playlist_ref!r} not found")
        attr = getattr(plist, "Attribute", 0)
        if attr != 0:
            raise ValueError(f"rekordbox playlist {playlist_ref!r} is not a regular playlist")

        songs = sorted(
            list(rb_db.get_playlist_songs(PlaylistID=plist.ID)),
            key=lambda s: getattr(s, "TrackNo", 0) or 0,
        )

        # Keep first occurrence of each desired ContentID; remove unwanted or duplicate entries.
        kept_ids: set[str] = set()
        to_remove: list[Any] = []
        for song in songs:
            cid = str(song.ContentID)
            if cid in desired_set and cid not in kept_ids:
                kept_ids.add(cid)
            else:
                to_remove.append(song)

        removed: list[str] = []
        for song in reversed(to_remove):
            rb_db.remove_from_playlist(plist, song)
            removed.append(str(song.ContentID))

        added: list[str] = []
        skipped: list[str] = []
        has_get_content = hasattr(rb_db, "get_content")
        for cid in desired_ids:
            if cid in kept_ids:
                continue
            if has_get_content and rb_db.get_content(ID=cid) is None:
                skipped.append(cid)
                continue
            rb_db.add_to_playlist(plist, cid)
            kept_ids.add(cid)
            added.append(cid)

        if added or removed:
            rb_db.commit()

        return {
            "playlist": str(playlist_ref),
            "added": added,
            "removed": removed,
            "skipped": skipped,
            "backup": str(backup_path) if backup_path is not None else None,
        }
    finally:
        if owns_db:
            rb_db.close()


# ---------- Standard audio file tag writer (cue-safe) ----------
_EASY_TAG_MAP: dict[str, str] = {
    "title": "title",
    "artist": "artist",
    "album": "album",
    "genre": "genre",
    "label": "organization",
    "year": "date",
    "comment": "comment",
    "bpm": "bpm",
    "key": "initialkey",
}


def _ensure_easyid3_keys() -> None:
    from mutagen.easyid3 import EasyID3
    from mutagen.id3 import COMM

    if "initialkey" not in EasyID3.valid_keys:
        EasyID3.RegisterTextKey("initialkey", "TKEY")

    if "comment" not in EasyID3.valid_keys:
        def _empty_desc_comms(id3: Any) -> list[Any]:
            return [f for f in id3.getall("COMM") if not getattr(f, "desc", "")]

        def _get_comment(id3: Any, _key: str) -> list[str]:
            if "COMM::eng" in id3:
                return list(id3["COMM::eng"].text)
            frames = _empty_desc_comms(id3)
            if not frames:
                raise KeyError("comment")
            return list(frames[0].text)

        def _set_comment(id3: Any, _key: str, value: list[str]) -> None:
            for frame in _empty_desc_comms(id3):
                if frame.HashKey != "COMM::eng":
                    del id3[frame.HashKey]
            if "COMM::eng" in id3:
                frame = id3["COMM::eng"]
                frame.encoding = 3
                frame.text = list(value)
            else:
                id3.add(COMM(encoding=3, lang="eng", desc="", text=list(value)))

        def _del_comment(id3: Any, _key: str) -> None:
            targets = [f.HashKey for f in _empty_desc_comms(id3)]
            if not targets:
                raise KeyError("comment")
            for hk in targets:
                del id3[hk]

        def _list_comment(id3: Any, _key: str) -> list[str]:
            return ["comment"] if _empty_desc_comms(id3) else []

        EasyID3.RegisterKey("comment", _get_comment, _set_comment, _del_comment, _list_comment)


def _format_easy_tag(field_name: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        value = s
    if field_name == "bpm":
        try:
            b = float(value)
        except (TypeError, ValueError):
            return None
        if b <= 0:
            return None
        if b.is_integer():
            return str(int(b))
        return f"{b:.2f}".rstrip("0").rstrip(".")
    if field_name == "year":
        if isinstance(value, (int, float)):
            return str(int(value))
        return str(value).strip()[:4] or None
    s = str(value).strip()
    return s if s else None


def write_audio_tags(file_path: str | Path, fields: dict[str, Any]) -> list[str]:
    """Update standard audio tags via `mutagen.File(..., easy=True)` without touching cue/GEOB frames."""
    import mutagen

    _ensure_easyid3_keys()
    audio = mutagen.File(str(file_path), easy=True)
    if audio is None:
        return []

    updates: list[tuple[str, str, str | None]] = []
    for fname, raw_val in fields.items():
        tag_key = _EASY_TAG_MAP.get(fname)
        if tag_key is None:
            continue
        updates.append((fname, tag_key, _format_easy_tag(fname, raw_val)))

    if not updates:
        return []

    if getattr(audio, "tags", True) is None and any(v is not None for _, _, v in updates):
        if hasattr(audio, "add_tags"):
            audio.add_tags()

    written: list[str] = []
    for fname, tag_key, formatted in updates:
        try:
            if formatted is None:
                if tag_key in audio:
                    del audio[tag_key]
                    written.append(fname)
            else:
                audio[tag_key] = [formatted]
                written.append(fname)
        except (KeyError, ValueError):
            # Format's easy tag interface does not support this key (e.g., initialkey on EasyMP4).
            continue

    if written:
        audio.save()
    return written
