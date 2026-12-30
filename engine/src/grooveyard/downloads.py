"""Streaming to disk: fetch the crate tracks that have no file yet.

Soulseek is asked first, YouTube second, and only for its 256 kbps Premium audio. A fetched file must be the same track and version as the
crate entry; it is then tagged, filed in the download folder and attached to the track.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

from . import config, db, library, soulseek, youtube
from .music import artists_of, base_title, fold, has_cyrillic, latin, parse_version, same_song, search_words
from .soulseek import Cancelled, Progress, RemoteFile, SoulseekError, TransferFailed
from .youtube import YouTubeError

log = logging.getLogger(__name__)
WORKERS = {"Soulseek": 8, "YouTube": 3}  # YouTube looks songs up in parallel, but downloads one at a time
DURATION_SLACK_S = 3
LOSSLESS = {".flac", ".wav", ".aiff", ".aif"}
SOULSEEK_EXT = LOSSLESS | {".mp3", ".m4a"}  # what both rekordbox and Serato play
STANDARD_KBPS = 320
MIN_KBPS = 192
MAX_BYTES = 500_000_000
MAX_TRIES = 6
ACTIVE = ("queued", "running")


class DownloadError(RuntimeError):
    """This source has no usable file for the track."""


class SaveError(RuntimeError):
    """The file cannot be written, so another source would not help."""


# ---------- matching ----------
def _same_length(track: dict, duration_s: float | None) -> bool | None:
    """None when either side does not say how long it is."""
    if not track["duration_ms"] or not duration_s:
        return None
    return abs(track["duration_ms"] / 1000 - duration_s) <= DURATION_SLACK_S


def _same_version(track: dict, title: str, length: bool | None) -> bool:
    """Files often leave out "Radio Edit" or "Extended Mix"; an equal length then settles it."""
    want, got = parse_version(track["title"])[2], parse_version(title)[2]
    if want == got:
        return True
    return length is True and {want, got} in ({"original", "radio"}, {"original", "extended"})


def _same_name(a: str, b: str) -> bool:
    """Equal folded names, or one name in Cyrillic and in Latin letters."""
    return a == b or (has_cyrillic(a) != has_cyrillic(b) and bool(latin(a)) and latin(a) == latin(b))


def matches(track: dict, artist: str, title: str, duration_s: float | None) -> bool:
    length = _same_length(track, duration_s)
    if length is False or not _same_version(track, title, length):
        return False
    if same_song(track["artist"], track["title"], artist, title):
        return True
    a, b = base_title(track["title"]), base_title(title)
    if not a or not (a == b or (length and _same_name(a, b))):
        return False
    return any(_same_name(x, y) for x in artists_of(track["artist"]) for y in artists_of(artist))


_LEAD = re.compile(r"^\s*(?:\(?\d{1,3}\)?[\s.)\]-]+|[A-D]\d{1,2}[\s.)-]+)(?=\S)", re.I)


def _title_in(name: str, same: Callable[[str], bool]) -> str | None:
    """The part of a file name from the song title that `same` accepts on, with its version, e.g.
    '01 - Artist - Title (X Remix)' -> 'Title (X Remix)'."""
    name = name.replace("_", " ")
    for sep in (r"\s+-\s+", r"-"):
        parts = re.split(sep, name)
        for i, part in enumerate(parts):
            for p in (part, _LEAD.sub("", part, count=1)):
                if same(base_title(p)):
                    return " - ".join([p, *parts[i + 1:]])
    return None


def matches_path(track: dict, path: str, duration_s: float | None) -> bool:
    """Whether a shared file's path names this track. The artist may be in a folder name."""
    path = path.replace("/", "\\")
    folders, _, name = path.rpartition("\\")
    stem = os.path.splitext(name)[0]
    wanted, length = base_title(track["title"]), _same_length(track, duration_s)
    if length is False or not wanted:
        return False
    title = _title_in(stem, lambda t: t == wanted)
    if title is None and length:  # the title in the other alphabet counts only with an equal length
        title = _title_in(stem, lambda t: _same_name(t, wanted))
    if title is None:
        return False
    where = f" {fold(folders.replace('_', ' '))} {fold(stem.replace('_', ' '))} "
    names = artists_of(track["artist"])
    if not any(f" {a} " in where for a in names):
        where_latin = f" {latin(where)} "
        if not any(has_cyrillic(a + where) and latin(a) and f" {latin(a)} " in where_latin for a in names):
            return False
    return _same_version(track, title, length)


# ---------- names in Cyrillic ----------
def _cyrillic_names(artist: str) -> list[str]:
    """'Оксана Почепа (Акула)' is two names, 'Chi-Li (Чи-Ли)' one."""
    return [n for part in re.split(r"[()\[\],]", artist) if has_cyrillic(n := part.strip())]


def cyrillic_artists(track: dict) -> list[str]:
    """How the artist is written in Cyrillic, best guess first. Spotify gives Russian artists Latin names,
    while files and YouTube mostly have the Russian ones. Empty when that is not needed or not known."""
    artist = track["artist"] or ""
    if not has_cyrillic(track["title"]) or has_cyrillic(artist) or not artists_of(artist):
        return []
    key = f"cyrillic-artist:{fold(artist)}"
    if (known := db.cache_get(key, 365 * 86400)) is not None:
        return known
    try:
        from ytmusicapi import YTMusic

        hits = YTMusic().search(f"{artist} {track['title']}", filter="songs", limit=10) or []
    except Exception as e:  # noqa: BLE001  the search still works without it
        log.info("artist name lookup failed: %s", e)
        return []
    names = _names_from(track, hits)
    if names:
        db.cache_put(key, names)
    return names


def _names_from(track: dict, hits: list[dict]) -> list[str]:
    ours = artists_of(track["artist"])
    sure: list[str] = []
    for h in hits:
        for name in (n for a in h.get("artists") or [] for n in _cyrillic_names(a.get("name") or "")):
            if any(_same_name(fold(name), a) for a in ours):
                sure.append(name)
    if sure:
        return list(dict.fromkeys(sorted(sure, key=lambda n: not _same_name(fold(n), ours[0]))))
    for h in hits:  # 'Vintage' is 'Винтаж': a near spelling on the same recording
        names = [n for a in h.get("artists") or [] for n in _cyrillic_names(a.get("name") or "")]
        title, seconds = h.get("title") or "", h.get("duration_seconds") or _seconds(h.get("duration"))
        if (base_title(title) == base_title(track["title"]) and _same_length(track, seconds) and _same_version(track, title, True)
                and any(SequenceMatcher(None, latin(n), latin(a)).ratio() >= 0.6 for n in names for a in ours)):
            return names
    return []


def _with_names(track: dict, names: list[str]) -> dict:
    """The track with every spelling of its artist, for matching."""
    return {**track, "artist": ", ".join([track["artist"] or "", *names])} if names else track


# ---------- Soulseek ----------
def _kbps(f: RemoteFile) -> int:
    if f.bitrate:
        return f.bitrate
    return int(f.size * 8 / f.duration_s / 1000) if f.duration_s else 0


def _tier(f: RemoteFile) -> int:
    """0 meets the quality standard; higher is worse."""
    if soulseek.extension(f.path) in LOSSLESS:
        return 0
    k = _kbps(f)
    return 0 if k >= STANDARD_KBPS else 1 if k >= 256 else 2 if k >= MIN_KBPS else 3


def rank(files: list[RemoteFile], fits: Callable[[RemoteFile], bool], standard_only: bool = False) -> list[RemoteFile]:
    """The usable files among those that fit the track, best first, one per user."""
    fit = [
        f for f in files
        if soulseek.extension(f.path) in SOULSEEK_EXT and 0 < f.size <= MAX_BYTES
        and _tier(f) <= (0 if standard_only else 2) and fits(f)
    ]
    fit.sort(key=lambda f: (_tier(f), not f.free_slot, f.duration_s is None, f.queue, -f.speed))
    seen: set[str] = set()
    return [f for f in fit if not (f.username in seen or seen.add(f.username))]


def queries(track: dict, names: list[str] | None = None) -> list[str]:
    """Searches to try in turn. Every word has to be in the path, so only the certain ones are used.
    `names` are other spellings of the artist, used in place of the first one."""
    def words(text: str) -> str:
        return " ".join(re.sub(r"[^\w]+|_", " ", text.lower()).split())

    title = re.sub(r"\(.*?\)|\[.*?\]", " ", track["title"])
    title = re.sub(r"\s-\s.*$|\b(?:feat|ft|featuring)\b.*$", "", title, flags=re.I)
    who = parse_version(track["title"])[2].partition(":")[2]
    if has_cyrillic(who):
        who = ""  # it has lost its й by now
    artist = re.split(r"\s*(?:,|&|;|\bfeat\b|\bft\b)", track["artist"] or "", maxsplit=1, flags=re.I)[0]
    plain = search_words(title)
    if has_cyrillic(title):
        tries = [f"{search_words((names or [artist])[0])} {plain} {who}", f"{plain} {who}"]
        if "ё" in title.lower():
            tries.append(f"{words(title)} {who}")
    else:
        first = artists_of(track["artist"])
        tries = [f"{words(artist)} {words(title)} {who}", f"{search_words(artist) if has_cyrillic(artist) else ''.join(first[:1])} {plain} {who}"]
        if len(plain.split()) >= 3:  # some artist names are blocked by the server
            tries.append(f"{plain} {who}")
    return list(dict.fromkeys(" ".join(q.split()) for q in tries if plain))


def from_soulseek(track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> Iterator[Path]:
    names = cyrillic_artists(track)
    known = _with_names(track, names)
    checked: dict[tuple[str, float | None], bool] = {}  # results are ranked again while they come in

    def fits(f: RemoteFile) -> bool:
        key = (f.path, f.duration_s)
        if key not in checked:
            checked[key] = matches_path(known, *key)
        return checked[key]

    def enough(files: list[RemoteFile]) -> bool:
        return sum(f.free_slot and _tier(f) == 0 for f in rank(files, fits)) >= 5

    ranked: list[RemoteFile] = []
    for q in queries(track, names):
        ranked = rank(soulseek.search(q, enough, progress, cancel), fits, upgrade)
        if ranked:
            break
    problem = None
    left = ranked[:MAX_TRIES]
    while left:
        try:
            path, sent = soulseek.download(left, progress, cancel)
        except TransferFailed as e:
            problem = e
            break
        yield path
        left = left[left.index(sent) + 1:]  # reached only when the file turned out to be wrong
    if problem:
        raise DownloadError(f"{len(ranked)} found, but none could be downloaded ({problem})")
    if not ranked:
        raise DownloadError("no 320 kbps or lossless copy found" if upgrade else "not found")


# ---------- YouTube ----------
def _seconds(text: str | None) -> int | None:
    try:
        parts = [int(p) for p in (text or "").split(":")]
    except ValueError:
        return None
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts))) or None


def _youtube_ids(track: dict) -> list[str]:
    """Videos that are this track: the one already known for it, then songs, then other uploads."""
    from ytmusicapi import YTMusic

    yt = YTMusic()
    known = _with_names(track, cyrillic_artists(track))
    ids: list[str] = []
    if track["youtube_id"]:
        try:
            d = yt.get_song(track["youtube_id"]).get("videoDetails") or {}
            if _video_matches(known, d.get("title") or "", (d.get("author") or "").removesuffix(" - Topic"), int(d.get("lengthSeconds") or 0) or None):
                ids.append(track["youtube_id"])
        except Exception as e:  # noqa: BLE001
            log.info("YouTube video details failed: %s", e)
    for kind in ("songs", "videos"):
        if ids:
            break
        for h in yt.search(f"{track['artist']} {track['title']}", filter=kind, limit=10) or []:
            seconds = h.get("duration_seconds") or _seconds(h.get("duration"))
            artist = ", ".join(a.get("name") or "" for a in h.get("artists") or [])
            if h.get("videoId") and _video_matches(known, h.get("title") or "", artist, seconds):
                ids.append(h["videoId"])
    return list(dict.fromkeys(ids))[:3]


def _video_matches(track: dict, title: str, artist: str, seconds: int | None) -> bool:
    return matches(track, artist, title, seconds) or matches_path(track, f"{artist}\\{title.replace('/', ' ')}.x", seconds)


def from_youtube(track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> Iterator[Path]:
    if upgrade and (track["bitrate"] or 0) >= youtube.MIN_KBPS:
        return  # 256 kbps would not be a real gain
    if not youtube.configured():
        raise DownloadError("sign in with YouTube Premium in Settings to get 256 kbps")
    progress(0.0, "searching YouTube")
    ids = _youtube_ids(track)
    if not ids:
        raise DownloadError("not found")
    problem = None
    for vid in ids:
        try:
            path = youtube.audio(vid, progress, cancel)
        except YouTubeError as e:
            problem = e
            continue
        yield path
    if problem:
        raise DownloadError(str(problem))


SOURCES: list[tuple[str, Callable[..., Iterator[Path]]]] = [("Soulseek", from_soulseek), ("YouTube", from_youtube)]


# ---------- filing ----------
def folder() -> Path:
    s = config.Settings.load()
    if s.download_folder:
        return Path(s.download_folder)
    return Path(s.music_folders[0] if s.music_folders else Path.home() / "Music") / "Grooveyard"


def _file_name(track: dict) -> str:
    name = f"{track['artist']} - {track['title']}" if track["artist"] else track["title"]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = " ".join(name.split())[:150].rstrip(". ")
    return f"{name or 'track'}{'_' if '-' not in name else ''}"  # a bare "CON" or "NUL" is reserved on Windows


def _check(track: dict, path: Path) -> dict:
    """Read the file's real length and bitrate, and refuse a file that is not the track."""
    tags = library._tags(path)
    if not tags["duration_ms"]:
        raise DownloadError("the file is not readable audio")
    if _same_length(track, tags["duration_ms"] / 1000) is False:
        raise DownloadError("the file has a different length")
    return tags


def _write_tags(track: dict, path: Path) -> None:
    from mutagen.id3 import TALB, TIT2, TPE1

    f = library._open_tags(path)
    if f is None:
        raise DownloadError("the file is not readable audio")
    if f.tags is None:
        f.add_tags()
    values = {"title": track["title"], "artist": track["artist"], "album": track["album"]}
    if path.suffix.lower() in (".wav", ".aiff", ".aif"):  # no easy tags there
        for frame, value in ((TIT2, values["title"]), (TPE1, values["artist"]), (TALB, values["album"])):
            if value:
                f.tags.setall(frame.__name__, [frame(encoding=3, text=[value])])
    else:
        for name, value in values.items():
            if value:
                f[name] = [value]
    f.save()


def _file(track: dict, path: Path) -> int:
    """Tag a checked file, move it into the download folder and attach it. Returns its bitrate."""
    _write_tags(track, path)
    tags = library._tags(path)
    dest = folder()
    dest.mkdir(parents=True, exist_ok=True)
    name, n = _file_name(track), 1
    while True:
        target = dest / f"{name}{f' ({n})' if n > 1 else ''}{path.suffix.lower()}"
        try:
            target.open("xb").close()  # claims the name, so two workers never pick the same
            break
        except FileExistsError:
            n += 1
    part = target.with_name(target.name + ".part")
    try:
        shutil.move(path, part)
        os.replace(part, target)
        stored = library.norm_path(str(target))
        conn = db.connect()
        with db.tx(conn):
            if not conn.execute("SELECT 1 FROM tracks WHERE id=?", (track["id"],)).fetchone():
                raise DownloadError("the track is no longer in Grooveyard")
            scanned = conn.execute("SELECT track_id FROM track_files WHERE file_path=?", (stored,)).fetchone()
            if scanned and scanned[0] != track["id"]:  # a folder scan got here first
                db.merge_tracks(track["id"], scanned[0], conn)
            db.attach_file(track["id"], stored, bitrate=tags["bitrate"], conn=conn)
            conn.execute("UPDATE tracks SET duration_ms=COALESCE(duration_ms, ?) WHERE id=?", (tags["duration_ms"], track["id"]))
            library._stamp(stored, target, conn)
    except BaseException:
        part.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise
    return tags["bitrate"] or 0


def _save_file(track: dict, path: Path) -> int:
    try:
        return _file(track, path)
    except OSError as e:
        raise SaveError(f"Could not save the file in {folder()}: {e}") from e


# ---------- queue ----------
# One pool per source, so tracks waiting for YouTube never hold up Soulseek.
_pools = {name: ThreadPoolExecutor(max_workers=n, thread_name_prefix=f"download-{name}") for name, n in WORKERS.items()}
_lock = threading.Lock()
_live: dict[int, dict] = {}  # downloads queued or running in this process, by track


def _fetch(name: str, source: Callable[..., Iterator[Path]], track: dict, upgrade: bool, progress: Progress, cancel: threading.Event) -> None:
    """Fetch and file a track from one source, or raise DownloadError with the reason."""
    if name == "Soulseek" and not soulseek.configured():
        raise DownloadError("no login in Settings")
    rejected = None
    try:
        for path in source(track, upgrade, progress, cancel):
            try:
                tags = _check(track, path)
                if name == "YouTube" and (tags["bitrate"] or 0) < youtube.MIN_KBPS:
                    raise DownloadError("no 256 kbps version offered")
                if upgrade and name == "Soulseek" and db.quality_status(str(path), tags["bitrate"]) == "low":
                    raise DownloadError("the file is below 320 kbps")
                progress(1.0, "saving")
                _save_file(track, path)
                return
            except DownloadError as e:
                rejected = e
            finally:
                path.unlink(missing_ok=True)
    except (Cancelled, SaveError, DownloadError):
        raise
    except SoulseekError as e:
        raise DownloadError(str(e)) from e
    except Exception as e:  # noqa: BLE001  one source must not stop the other
        log.exception("%s failed", name)
        raise DownloadError(f"{type(e).__name__}: {e}") from e
    raise rejected or DownloadError("no better copy found")


def _save(tid: int, status: str, **fields) -> None:
    row = {"source": None, "error": None, **fields}
    db.connect().execute(
        "INSERT OR REPLACE INTO downloads (track_id, status, source, error, updated_at)"
        " SELECT id, ?, ?, ?, ? FROM tracks WHERE id=?",
        (status, row["source"], row["error"], time.time(), tid),
    )


def _submit(tid: int, item: dict, step: int) -> None:
    name = SOURCES[step][0]
    _pools[name].submit(_run, tid, item, step)


def _run(tid: int, item: dict, step: int) -> None:
    """Try one source; when it has no file, queue the track for the next one."""
    def progress(fraction: float, message: str) -> None:
        item["progress"], item["message"] = round(min(max(fraction, 0.0), 1.0), 3), message

    name, source = SOURCES[step]
    moved_on = False
    try:
        if item["cancel"].is_set():
            raise Cancelled
        item["status"] = "running"
        track = db.one("SELECT * FROM tracks WHERE id=?", (tid,))
        if not track or (track["file_path"] and not item["upgrade"]):
            db.connect().execute("DELETE FROM downloads WHERE track_id=?", (tid,))
            return
        try:
            _fetch(name, source, track, item["upgrade"], progress, item["cancel"])
            _save(tid, "done", source=name)
        except DownloadError as e:
            item["problems"].append(f"{name}: {e}")
            if step + 1 == len(SOURCES):
                raise DownloadError(". ".join(item["problems"])) from e
            progress(0.0, f"waiting for {SOURCES[step + 1][0]}")
            _submit(tid, item, step + 1)
            moved_on = True
    except Cancelled:
        db.connect().execute("DELETE FROM downloads WHERE track_id=?", (tid,))
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, (DownloadError, SaveError)):
            log.exception("download of track %s failed", tid)
        _save(tid, "failed", error=str(e) or type(e).__name__)
    finally:
        if not moved_on:
            with _lock:
                _live.pop(tid, None)


def start(track_ids: list[int]) -> int:
    """Queue tracks. A track that already has a file is looked up again for a better copy."""
    if soulseek.configured():
        soulseek.reset()
    n = 0
    for tid in track_ids:
        track = db.one("SELECT t.id, t.file_path, f.quality_status FROM tracks t"
                       " LEFT JOIN track_files f ON f.track_id=t.id AND f.is_primary=1 WHERE t.id=?", (tid,))
        if not track:
            raise ValueError("no such track")
        upgrade = bool(track["file_path"])
        if upgrade and track["quality_status"] in ("ok", "lossless"):
            continue
        with _lock:
            if tid in _live:
                continue
            item = _live[tid] = {"status": "queued", "progress": 0.0, "message": "queued", "upgrade": upgrade,
                                "problems": [], "cancel": threading.Event()}
        _submit(tid, item, 0)
        n += 1
    return n


def missing(crate_id: int) -> list[int]:
    return [r["id"] for r in db.rows(
        "SELECT t.id FROM crate_tracks ct JOIN tracks t ON t.id=ct.track_id"
        " WHERE ct.crate_id=? AND t.file_path IS NULL ORDER BY ct.position IS NULL, ct.position, ct.added_at",
        (crate_id,),
    )]


def cancel(track_ids: list[int]) -> None:
    with _lock:
        for tid in track_ids:
            if tid in _live:
                _live[tid]["cancel"].set()
                _live[tid]["message"] = "stopping"


def states(track_ids: list[int]) -> dict[int, dict]:
    """Download state per track: what runs now, else how the last download ended."""
    wanted = set(track_ids)
    out = {
        r["track_id"]: {"status": r["status"], "progress": 1.0, "message": None, "source": r["source"], "error": r["error"]}
        for r in db.rows("SELECT * FROM downloads") if r["track_id"] in wanted
    }
    with _lock:
        for tid, item in _live.items():
            if tid in wanted:
                out[tid] = {"status": item["status"], "progress": item["progress"], "message": item["message"], "source": None, "error": None}
    return out


def clear_cache() -> None:
    """Remove files a download left behind when the app was closed."""
    for p in config.cache_dir("downloads").iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
